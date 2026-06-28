import torch
import torch.nn as nn
from copy import deepcopy


class MAML:
    def __init__(self, model, inner_lr=0.01, outer_lr=0.001,
                 inner_steps=5, class_weights=None):
        self.model       = model
        self.inner_lr    = inner_lr
        self.outer_lr    = outer_lr
        self.inner_steps = inner_steps
        self.optimizer   = torch.optim.Adam(
            model.parameters(), lr=outer_lr
        )
        # Class weights to handle imbalance
        if class_weights is not None:
            weights = torch.FloatTensor(class_weights)
        else:
            weights = torch.FloatTensor([1.0, 2.5])
        self.criterion = nn.CrossEntropyLoss(weight=weights)

    def inner_loop(self, support_X, support_y):
        adapted_model = deepcopy(self.model)
        # Use weighted loss in inner loop too
        weights = self.criterion.weight.clone()
        inner_criterion = nn.CrossEntropyLoss(weight=weights)
        inner_opt = torch.optim.SGD(
            adapted_model.parameters(), lr=self.inner_lr
        )
        adapted_model.train()
        for _ in range(self.inner_steps):
            inner_opt.zero_grad()
            loss = inner_criterion(
                adapted_model(support_X), support_y
            )
            loss.backward()
            inner_opt.step()
        return adapted_model

    def outer_loop(self, episodes, device):
        self.model.train()
        self.optimizer.zero_grad()

        meta_loss = 0.0
        all_preds, all_labels = [], []

        for support_X, support_y, query_X, query_y in episodes:
            support_X = torch.FloatTensor(support_X).to(device)
            support_y = torch.LongTensor(support_y).to(device)
            query_X   = torch.FloatTensor(query_X).to(device)
            query_y   = torch.LongTensor(query_y).to(device)

            adapted  = self.inner_loop(support_X, support_y)
            adapted.train()
            outputs  = adapted(query_X)
            loss     = self.criterion(outputs, query_y)
            meta_loss += loss

            preds = outputs.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(query_y.cpu().numpy())

        meta_loss = meta_loss / len(episodes)
        meta_loss.backward()
        self.optimizer.step()

        return meta_loss.item(), all_preds, all_labels

    def evaluate(self, X, y, subject_ids, test_subjects,
                 n_support=5, device="cpu"):
        from src.data.episode_sampler import sample_episode

        all_preds, all_labels = [], []

        for subject in test_subjects:
            support_X, support_y, query_X, query_y = sample_episode(
                X, y, subject_ids, subject,
                n_support=n_support, n_query=50
            )
            support_X = torch.FloatTensor(support_X).to(device)
            support_y = torch.LongTensor(support_y).to(device)
            query_X   = torch.FloatTensor(query_X).to(device)

            adapted = self.inner_loop(support_X, support_y)
            adapted.eval()
            with torch.no_grad():
                preds = adapted(query_X).argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(query_y)

        return all_preds, all_labels
