from env import R2RBatch

# 只加载一条数据，batch_size=1
env = R2RBatch(
    feature_store='img_features/ResNet-152-imagenet.tsv',  # 替换为你自己的路径
    batch_size=1,
    splits=['val_seen']
)

# 修改 env 内部 sim 的渲染设置（临时 hack）
env.env.sim.setRenderingEnabled(True)

obs = env.reset()
print("Episode started. Visualization window should appear.")

# 执行几个随机动作
for _ in range(10):
    actions = [(0, 0, 0)]  # stay
    obs = env.step(actions)
    import time
    time.sleep(0.5)