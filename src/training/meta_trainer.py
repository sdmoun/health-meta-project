import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from src.data.episode_sampler import get_episodes
from src.models.maml_model import MAML


def meta_train(model, data_dir, epochs=30, n_episodes=50,
               n_support=5, n_query=15,
               inner_lr=0.01, outer_lr=0.001, inner_steps=5):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    X        = np.load(os.path.join(data_dir, "X.npy"))
    y        = np.load(os.path.join(data_dir, "y.npy"))
    subjects = np.load(os.path.join(data_dir, "subjects.npy"))

    # Split subjects
    train_subjects = [2,3,4,5,6,7,8,9,10,11,13,14,15]
    test_subjects  = [16, 17]

    print(f"Train subjects: {train_subjects}")
    print(f"Test subjects:  {test_subjects}")
    print(f"Episodes per epoch: {n_episodes}")
    print(f"Support set size: {n_support} per class")
    print()

    # Create MAML wrapper
    maml = MAML(model, inner_lr=inner_lr,
                outer_lr=outer_lr, inner_steps=inner_steps)

    history = {"meta_loss": [], "test_acc": [], "test_f1": []}

    for epoch in range(epochs):
        # Sample episodes from training subjects
        episodes = get_episodes(
            X, y, subjects,
            subjects=train_subjects,
            n_episodes=n_episodes,
            n_support=n_support,
            n_query=n_query
        )

        # Outer loop update
        avg_loss, train_preds, train_labels = maml.outer_loop(
            episodes, device
        )

        # Evaluate on test subjects
        test_preds, test_labels = maml.evaluate(
            X, y, subjects,
            test_subjects=test_subjects,
            n_support=n_support,
            device=device
        )

        test_acc = accuracy_score(test_labels, test_preds)
        test_f1  = f1_score(test_labels, test_preds,
                            average="weighted", zero_division=0)

        history["meta_loss"].append(avg_loss)
        history["test_acc"].append(test_acc)
        history["test_f1"].append(test_f1)

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Meta Loss: {avg_loss:.4f} | "
              f"Test Acc: {test_acc:.3f} | "
              f"Test F1: {test_f1:.3f}")

    # Save model
    os.makedirs("../results/models", exist_ok=True)
    torch.save(model.state_dict(),
               "../results/models/maml_model.pth")
    print("\nMAML model saved to results/models/maml_model.pth")

    return maml, history
