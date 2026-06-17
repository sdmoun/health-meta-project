import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import accuracy_score, f1_score


def load_data(data_dir):
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    subjects = np.load(os.path.join(data_dir, "subjects.npy"))
    return X, y, subjects


def train_model(model, data_dir, epochs=20, batch_size=64, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    X, y, subjects = load_data(data_dir)

    # Split by subject: train on S2-S15, test on S16-S17
    train_mask = np.isin(subjects, [2,3,4,5,6,7,8,9,10,11,13,14,15])
    test_mask  = np.isin(subjects, [16, 17])

    X_train, y_train = X[train_mask], y[train_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    print(f"Train windows: {len(X_train)}, Test windows: {len(X_test)}")

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t  = torch.FloatTensor(X_test)
    y_test_t  = torch.LongTensor(y_test)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size, shuffle=True
    )

    # Model, loss, optimizer
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training loop
    history = {"train_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(epochs):
        model.train()
        all_preds, all_labels, losses = [], [], []

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.cpu().numpy())
            losses.append(loss.item())

        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t.to(device))
            test_preds = test_outputs.argmax(dim=1).cpu().numpy()

        train_acc = accuracy_score(all_labels, all_preds)
        test_acc  = accuracy_score(y_test, test_preds)
        test_f1   = f1_score(y_test, test_preds, average="weighted")
        avg_loss  = np.mean(losses)

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | "
              f"Test Acc: {test_acc:.3f} | "
              f"Test F1: {test_f1:.3f}")

    # Save model
    os.makedirs("../results/models", exist_ok=True)
    torch.save(model.state_dict(), "../results/models/cnn1d_baseline.pth")
    print("\nModel saved to results/models/cnn1d_baseline.pth")

    return model, history
