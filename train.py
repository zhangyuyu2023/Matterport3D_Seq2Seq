import torch
import torch.nn as nn
from torch.autograd import Variable
from torch import optim
import torch.nn.functional as F

import os
import time
import numpy as np
import pandas as pd
from collections import defaultdict

from utils import read_vocab, write_vocab, build_vocab, Tokenizer, padding_idx, timeSince
from env import R2RBatch
from model import EncoderLSTM, AttnDecoderLSTM
from agent import Seq2SeqAgent, StopAgent, RandomAgent
from eval import Evaluation


TRAIN_VOCAB = 'tasks/R2R/data/train_vocab.txt'
TRAINVAL_VOCAB = 'tasks/R2R/data/trainval_vocab.txt'
RESULT_DIR = 'tasks/R2R/results/'
SNAPSHOT_DIR = 'tasks/R2R/snapshots/'
PLOT_DIR = 'tasks/R2R/plots/'

IMAGENET_FEATURES = 'img_features/ResNet-152-places365.tsv'
MAX_INPUT_LENGTH = 80

features = IMAGENET_FEATURES
batch_size = 100
max_episode_len = 20
word_embedding_size = 256
action_embedding_size = 32
hidden_size = 512
bidirectional = False
dropout_ratio = 0.6
learning_rate = 1e-4
weight_decay = 0.01
n_iters = 30000
model_prefix = 'seq2seq_scheduled_places365'


def get_feedback(iteration, total_iters=n_iters):
    if iteration < 8000:
        return 'teacher'          # 前 10k 步：纯监督
    elif iteration < 16000:
        return 'sample'           # 中间 20k 步：强制自回归（关键！）
    else:
        # 后期混合，但偏向 sample
        return 'sample' if np.random.rand() < 0.7 else 'teacher'


def train(train_env, encoder, decoder, n_iters, log_every=100, val_envs={}):
    ''' Train with scheduled sampling, 2-layer encoder, and delayed early stopping. '''

    agent = Seq2SeqAgent(train_env, "", encoder, decoder, max_episode_len)
    print('Training with scheduled sampling (teacher -> sample)')
    
    encoder_optimizer = optim.Adam(encoder.parameters(), lr=learning_rate, weight_decay=weight_decay)
    decoder_optimizer = optim.Adam(decoder.parameters(), lr=learning_rate, weight_decay=weight_decay)

    data_log = defaultdict(list)
    start = time.time()

    best_unseen_sr = 0.0
    patience = 6
    patience_counter = 0
    min_iter_for_early_stop = 25000

    for idx in range(0, n_iters, log_every):
        interval = min(log_every, n_iters - idx)
        iter = idx + interval
        data_log['iteration'].append(iter)

        current_feedback = get_feedback(iter)
        agent.train(encoder_optimizer, decoder_optimizer, interval, feedback=current_feedback)
        train_losses = np.array(agent.losses)
        agent.losses = []  # 清空losses列表
        assert len(train_losses) == interval
        train_loss_avg = np.average(train_losses)
        data_log['train loss'].append(train_loss_avg)
        loss_str = 'train loss: %.4f (feedback: %s)' % (train_loss_avg, current_feedback)

        current_unseen_sr = 0.0
        for env_name, (env, evaluator) in val_envs.items():
            agent.env = env
            agent.results_path = '%s%s_%s_iter_%d.json' % (RESULT_DIR, model_prefix, env_name, iter)

            agent.test(use_dropout=True, feedback=current_feedback, allow_cheat=True)
            val_losses = np.array(agent.losses)
            agent.losses = []
            val_loss_avg = np.average(val_losses)
            data_log['%s loss' % env_name].append(val_loss_avg)

            agent.test(use_dropout=False, feedback='argmax')
            agent.write_results()
            score_summary, _ = evaluator.score(agent.results_path)

            loss_str += ', %s loss: %.4f' % (env_name, val_loss_avg)
            for metric, val in score_summary.items():
                data_log['%s %s' % (env_name, metric)].append(val)
                if metric in ['success_rate', 'spl']:
                    loss_str += ', %s: %.3f' % (metric, val)
                    if env_name == 'val_unseen':
                        current_unseen_sr = val

        agent.env = train_env

        if current_unseen_sr > best_unseen_sr:
            best_unseen_sr = current_unseen_sr
            split_string = "-".join(train_env.splits)
            best_enc_path = '%s%s_%s_enc_best' % (SNAPSHOT_DIR, model_prefix, split_string)
            best_dec_path = '%s%s_%s_dec_best' % (SNAPSHOT_DIR, model_prefix, split_string)
            agent.save(best_enc_path, best_dec_path)

        if iter >= min_iter_for_early_stop:
            if current_unseen_sr > best_unseen_sr:
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print("Early stopping triggered at iter %d! Best val_unseen SR: %.3f" % (iter, best_unseen_sr))
                break

        print('%s (%d %d%%) %s' % (timeSince(start, float(iter)/n_iters),
                                    iter, float(iter)/n_iters*100, loss_str))

        df = pd.DataFrame(data_log)
        df.set_index('iteration')
        df_path = '%s%s_log.csv' % (PLOT_DIR, model_prefix)
        df.to_csv(df_path)

        split_string = "-".join(train_env.splits)
        enc_path = '%s%s_%s_enc_iter_%d' % (SNAPSHOT_DIR, model_prefix, split_string, iter)
        dec_path = '%s%s_%s_dec_iter_%d' % (SNAPSHOT_DIR, model_prefix, split_string, iter)
        agent.save(enc_path, dec_path)


def setup():
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    if not os.path.exists(TRAIN_VOCAB):
        write_vocab(build_vocab(splits=['train']), TRAIN_VOCAB)
    if not os.path.exists(TRAINVAL_VOCAB):
        write_vocab(build_vocab(splits=['train','val_seen','val_unseen']), TRAINVAL_VOCAB)


def generate_baseline_files():
    """ Generates baseline files for stop and random agents """
    vocab = read_vocab(TRAINVAL_VOCAB)
    tok = Tokenizer(vocab=vocab, encoding_length=MAX_INPUT_LENGTH)

    for split in ['val_seen', 'val_unseen']:
        env = R2RBatch(features, batch_size=batch_size, splits=[split], tokenizer=tok)
        
        # Stop Agent
        stop_agent = StopAgent(env, RESULT_DIR + f'{split}_stop_agent.json')
        stop_agent.test()
        stop_agent.write_results()
        
        # Random Agent
        random_agent = RandomAgent(env, RESULT_DIR + f'{split}_random_agent.json')
        random_agent.test()
        random_agent.write_results()


def test_submission():
    setup()
    generate_baseline_files()
    vocab = read_vocab(TRAINVAL_VOCAB)
    tok = Tokenizer(vocab=vocab, encoding_length=MAX_INPUT_LENGTH)
    train_env = R2RBatch(features, batch_size=batch_size, splits=['train', 'val_seen', 'val_unseen'], tokenizer=tok)

    enc_hidden_size = hidden_size // 2 if bidirectional else hidden_size
    encoder = EncoderLSTM(
        len(vocab), word_embedding_size, enc_hidden_size, padding_idx,
        dropout_ratio, bidirectional=bidirectional
    ).cuda()
    decoder = AttnDecoderLSTM(
        Seq2SeqAgent.n_inputs(), Seq2SeqAgent.n_outputs(),
        action_embedding_size, hidden_size, dropout_ratio
    ).cuda()
    
    train(train_env, encoder, decoder, n_iters)

    test_env = R2RBatch(features, batch_size=batch_size, splits=['test'], tokenizer=tok)
    agent = Seq2SeqAgent(test_env, "", encoder, decoder, max_episode_len)
    agent.results_path = '%s%s_%s_iter_%d.json' % (RESULT_DIR, model_prefix, 'test', n_iters)
    agent.test(use_dropout=False, feedback='argmax')
    agent.write_results()


def train_val():
    setup()
    generate_baseline_files()
    vocab = read_vocab(TRAIN_VOCAB)
    tok = Tokenizer(vocab=vocab, encoding_length=MAX_INPUT_LENGTH)
    train_env = R2RBatch(features, batch_size=batch_size, splits=['train'], tokenizer=tok)

    val_envs = {
        split: (
            R2RBatch(features, batch_size=batch_size, splits=[split], tokenizer=tok),
            Evaluation([split])
        ) for split in ['val_seen', 'val_unseen']
    }

    enc_hidden_size = hidden_size // 2 if bidirectional else hidden_size
    encoder = EncoderLSTM(
        len(vocab), word_embedding_size, enc_hidden_size, padding_idx,
        dropout_ratio, bidirectional=bidirectional
    ).cuda()
    decoder = AttnDecoderLSTM(
        Seq2SeqAgent.n_inputs(), Seq2SeqAgent.n_outputs(),
        action_embedding_size, hidden_size, dropout_ratio
    ).cuda()
    
    train(train_env, encoder, decoder, n_iters, val_envs=val_envs)


if __name__ == "__main__":
    train_val()
    # Uncomment the line below to run test_submission instead of train_val
    # test_submission()