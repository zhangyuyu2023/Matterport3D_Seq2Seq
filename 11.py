import matplotlib.pyplot as plt

# 数据
iterations = [8000, 16000, 25500]

# val_seen
sr_seen = [0.0735, 0.2471, 0.2686]
spl_seen = [0.0631, 0.1989, 0.2405]
oracle_seen = [0.1294, 0.3676, 0.3882]
nav_error_seen = [8.897, 6.986, 7.476]

# val_unseen
sr_unseen = [0.0622, 0.1443, 0.2005]
spl_unseen = [0.0508, 0.1196, 0.1751]
oracle_unseen = [0.1281, 0.2248, 0.2835]
nav_error_unseen = [8.888, 8.281, 8.346]

# 创建子图
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('R2R Model Performance vs Training Iterations', fontsize=16)

# Success Rate
axs[0, 0].plot(iterations, sr_seen, 'o-', label='val_seen')
axs[0, 0].plot(iterations, sr_unseen, 's--', label='val_unseen')
axs[0, 0].set_title('Success Rate')
axs[0, 0].set_xlabel('Iteration')
axs[0, 0].set_ylabel('Success Rate')
axs[0, 0].legend()
axs[0, 0].grid(True)

# SPL
axs[0, 1].plot(iterations, spl_seen, 'o-', label='val_seen')
axs[0, 1].plot(iterations, spl_unseen, 's--', label='val_unseen')
axs[0, 1].set_title('SPL (Success weighted by Path Length)')
axs[0, 1].set_xlabel('Iteration')
axs[0, 1].set_ylabel('SPL')
axs[0, 1].legend()
axs[0, 1].grid(True)

# Oracle Success Rate
axs[1, 0].plot(iterations, oracle_seen, 'o-', label='val_seen')
axs[1, 0].plot(iterations, oracle_unseen, 's--', label='val_unseen')
axs[1, 0].set_title('Oracle Success Rate')
axs[1, 0].set_xlabel('Iteration')
axs[1, 0].set_ylabel('Oracle SR')
axs[1, 0].legend()
axs[1, 0].grid(True)

# Navigation Error
axs[1, 1].plot(iterations, nav_error_seen, 'o-', label='val_seen')
axs[1, 1].plot(iterations, nav_error_unseen, 's--', label='val_unseen')
axs[1, 1].set_title('Navigation Error (meters)')
axs[1, 1].set_xlabel('Iteration')
axs[1, 1].set_ylabel('Nav Error')
axs[1, 1].legend()
axs[1, 1].grid(True)
axs[1, 1].invert_yaxis()  # Lower error is better

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()