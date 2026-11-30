import matplotlib.pyplot as plt


def plot_accuracy(train_acc, val_acc):
    plt.plot(train_acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy vs. Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig('results/training_accuracy.png')
    plt.close()


def plot_loss(train_loss, val_loss):
    plt.plot(train_loss, label='Training Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss vs. Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('results/training_loss.png')
    plt.close()


def plot_accuracy_vs_pruning(prune_pct, accs):
    plt.plot(prune_pct, accs, marker='o')
    plt.title('Test Accuracy vs. Pruning')
    plt.xlabel('Pruning (%)')
    plt.ylabel('Test Accuracy')
    plt.ylim(0, 1)
    plt.savefig('results/accuracy_vs_pruning.png')
    plt.close()


def plot_size(stages, sizes_kb):
    plt.bar(stages, sizes_kb)
    plt.title('Model Size at Each Compression Stage')
    plt.xlabel('Stage')
    plt.ylabel('Model Size (KB)')
    plt.savefig('results/model_size.png')
    plt.close()


def plot_speed(stages, times_ms):
    plt.bar(stages, times_ms)
    plt.title('Inference Time at Each Compression Stage')
    plt.xlabel('Stage')
    plt.ylabel('Inference Time (ms per image)')
    plt.savefig('results/inference_time.png')
    plt.close()
