# test_plots.py — tries out plots.py with FAKE training numbers so you can
# see what the charts look like before Malek's real training log exists.
#
# Run from the PROJECT folder (trashboys/), not from inside optimize/:
#     python optimize/test_plots.py
# plots.py saves to 'results/...', which only works from the project folder.

from plots import (plot_accuracy, plot_loss,
                   plot_accuracy_vs_pruning, plot_size, plot_speed)

if __name__ == "__main__":
    # Fake training log: one number per epoch, 10 epochs.
    # These replace history.history[...] from your Keras lab. Our NumPy model
    # has no history object, so the numbers come in as plain lists instead.
    # Accuracy goes UP and loss goes DOWN, like a normal training run.
    # Validation is a bit worse than training (the model has seen the training
    # images, so it does better on them).
    train_acc  = [0.55, 0.66, 0.72, 0.76, 0.79, 0.81, 0.83, 0.84, 0.85, 0.86]
    val_acc    = [0.53, 0.63, 0.69, 0.73, 0.76, 0.78, 0.80, 0.81, 0.82, 0.83]
    train_loss = [0.98, 0.80, 0.68, 0.59, 0.52, 0.47, 0.43, 0.40, 0.37, 0.35]
    val_loss   = [1.00, 0.84, 0.73, 0.65, 0.59, 0.55, 0.52, 0.50, 0.49, 0.48]

    # Plot 1 -> results/training_accuracy.png
    plot_accuracy(train_acc, val_acc)

    # Plot 2 -> results/training_loss.png
    plot_loss(train_loss, val_loss)

    print("Saved results/training_accuracy.png and results/training_loss.png")

    # ---- Compression charts (numbers will come from measure.py) -------------
    # Fake results: in the real project each number is one call to a
    # measure.py function on that model version.

    # Plot 3 -> results/accuracy_vs_pruning.png  (LINE chart)
    # accs[k] = accuracy(predict_for_that_pruning_level, X_test, y_test)
    # 0% = the unpruned baseline. Accuracy should drop slowly, then faster at 90%.
    prune_pct = [0, 50, 70, 90]
    accs      = [0.85, 0.84, 0.82, 0.74]
    plot_accuracy_vs_pruning(prune_pct, accs)

    # Plot 4 -> results/model_size.png  (BAR chart)
    # sizes_kb[k] = model_size(weights_file_for_that_stage) / 1024
    # (model_size returns bytes; / 1024 turns bytes into KB)
    stages   = ["Baseline", "Pruned", "Quantized", "Huffman"]
    sizes_kb = [400, 210, 60, 40]
    plot_size(stages, sizes_kb)

    # Plot 5 -> results/inference_time.png  (BAR chart)
    # times_ms[k] = inference_time(predict_for_that_stage, X_test) * 1000
    # (inference_time returns seconds; * 1000 turns seconds into ms)
    # Speed may barely change: zeros still get multiplied unless the code
    # skips them, so don't be surprised if these bars are close.
    times_ms = [10.2, 10.0, 9.9, 10.1]
    plot_speed(stages, times_ms)

    print("Saved results/accuracy_vs_pruning.png, results/model_size.png, results/inference_time.png")

    # What to look for when you open the images:
    # - Accuracy rising, loss falling.
    # - If the validation loss starts going UP while training loss keeps
    #   going down, the model is overfitting (memorizing the training images).
    # - The x-axis starts at 0, same as your lab: plt.plot(list) numbers the
    #   points 0, 1, 2, ... so "epoch 0" is the first epoch.
