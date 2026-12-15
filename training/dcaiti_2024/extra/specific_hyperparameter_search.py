import os

import numpy as np
import optuna
import sklearn.metrics as skm
import torch
import yaml
from fastai.basics import *
from fastai.callback.core import Callback
from fastai.callback.tracker import EarlyStoppingCallback
from tsai.all import *


def load_config():
    """
    Load the configuration from the YAML file.

    Returns:
        dict: The configuration dictionary.
    """
    with open('dcaiti_2024/config/training_config.yaml', 'r') as file:
        return yaml.safe_load(file)


config = load_config()


def load_and_preprocess_data(config):
    """
    Load and preprocess the data from the paths specified in the config.

    Args:
        config (dict): The configuration dictionary.

    Returns:
        tuple: X_train, y_train, X_val, y_val, X_test, y_test
    """
    X_train = np.load(config['paths']['train_data'], allow_pickle=True)
    y_train = np.load(config['paths']['train_labels'],
                      allow_pickle=True).ravel()
    X_val = np.load(config['paths']['val_data'], allow_pickle=True)
    y_val = np.load(config['paths']['val_labels'], allow_pickle=True).ravel()
    X_test = np.load(config['paths']['test_data'], allow_pickle=True)
    y_test = np.load(config['paths']['test_labels'], allow_pickle=True).ravel()

    X_train = np.transpose(X_train, (0, 2, 1))
    X_val = np.transpose(X_val, (0, 2, 1))
    X_test = np.transpose(X_test, (0, 2, 1))

    return X_train, y_train, X_val, y_val, X_test, y_test


X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess_data(
    config)


def create_data_loaders(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Create DataLoaders for training, validation, and testing.

    Args:
        X_train, y_train, X_val, y_val, X_test, y_test: Training, validation, and test data and labels.

    Returns:
        tuple: dls (DataLoaders), test_dl (DataLoader for test data)
    """
    X, y, splits = combine_split_data([X_train, X_val], [y_train, y_val])
    bs = 64
    tfms = [None, [Categorize()]]
    dsets = TSDatasets(X, y, tfms=tfms, splits=splits)
    dls = TSDataLoaders.from_dsets(
        dsets.train, dsets.valid, bs=bs, batch_tfms=TSStandardize(by_var=True))
    test_ds = dls.valid.dataset.add_test(X_test, y_test)
    test_dl = dls.valid.new(test_ds)
    return dls, test_dl


dls, test_dl = create_data_loaders(
    X_train, y_train, X_val, y_val, X_test, y_test)


class SaveBestModel(Callback):
    """
    Callback to save the best model during training.

    Args:
        model_name (str): Name of the model for saving.
    """

    def __init__(self, model_name):
        self.best_accuracy = 0
        self.model_name = model_name
        os.makedirs("dcaiti_2024/extra/models", exist_ok=True)

    def after_epoch(self):
        current_accuracy = float(self.learn.recorder.metrics[-1].value)
        if current_accuracy > self.best_accuracy:
            self.best_accuracy = current_accuracy
            model_path = f"dcaiti_2024/extra/models/best_{self.model_name}.pth"
            torch.save(self.learn.model, model_path)
            print(
                f"Saved new best model {model_path} with validation accuracy: {current_accuracy:.4f}")


# Define the architectures to use
architectures = {
    'MLP': MLP,
    'LSTM': LSTM,
    'LSTMPlus': LSTMPlus,
    'GRU': GRU,
    'TCN': TCN,
    'GRUPlus': GRUPlus,
    'TST': TST
}


def objective(trial, model_class, callback):
    """
    Objective function for Optuna hyperparameter optimization.

    Args:
        trial (optuna.trial.Trial): Optuna trial object.
        model_class (class): The model architecture class.
        callback (Callback): Callback for saving the best model.

    Returns:
        float: The validation accuracy of the model.
    """
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-3)
    if model_class in [LSTM, GRU, LSTMPlus, GRUPlus]:
        hidden_size = trial.suggest_int('hidden_size', 32, 256)
        n_layers = trial.suggest_int('n_layers', 1, 3)
        rnn_dropout = trial.suggest_uniform('rnn_dropout', 0, 0.5)
        bidirectional = trial.suggest_categorical(
            'bidirectional', [True, False])
        fc_dropout = trial.suggest_uniform('fc_dropout', 0, 0.5)
        model = model_class(
            c_in=dls.vars,
            c_out=dls.c,
            hidden_size=hidden_size,
            n_layers=n_layers,
            rnn_dropout=rnn_dropout,
            bidirectional=bidirectional,
            fc_dropout=fc_dropout
        )
    elif model_class == TCN:
        layers = [trial.suggest_int(f'layer_{i}', 16, 64) for i in range(8)]
        ks = trial.suggest_int('kernel_size', 3, 9)
        conv_dropout = trial.suggest_uniform('conv_dropout', 0.0, 0.5)
        fc_dropout = trial.suggest_uniform('fc_dropout', 0.0, 0.5)
        model = model_class(c_in=dls.vars, c_out=dls.c, layers=layers,
                            ks=ks, conv_dropout=conv_dropout, fc_dropout=fc_dropout)
    elif model_class == MLP:
        layers = [trial.suggest_int(f'layer_{i}', 32, 500) for i in range(3)]
        ps = [trial.suggest_uniform(
            f'dropout_{i}', 0.1, 0.5) for i in range(3)]
        use_bn = trial.suggest_categorical('use_bn', [True, False])
        bn_final = trial.suggest_categorical('bn_final', [True, False])
        lin_first = trial.suggest_categorical('lin_first', [True, False])
        fc_dropout = trial.suggest_uniform('fc_dropout', 0.0, 0.5)
        model = model_class(c_in=dls.vars, c_out=dls.c, seq_len=dls.len,
                            layers=layers, ps=ps, use_bn=use_bn,
                            bn_final=bn_final, lin_first=lin_first,
                            fc_dropout=fc_dropout)
    elif model_class == TST:
        d_model = trial.suggest_int('d_model', 32, 128)
        n_heads = trial.suggest_int('n_heads', 2, 8)
        d_ff = trial.suggest_int('d_ff', 32, 256)
        dropout = trial.suggest_uniform('dropout', 0.1, 0.5)
        model = model_class(c_in=dls.vars, c_out=dls.c, seq_len=dls.len, max_seq_len=dls.len,
                            d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)

    learn = Learner(dls, model, metrics=[accuracy], cbs=[
        EarlyStoppingCallback(monitor='valid_loss', patience=10),
        callback
    ])

    try:
        learn.fit_one_cycle(50, lr)
        final_val_accuracy = learn.recorder.metrics[-1].value
        return final_val_accuracy
    except Exception as e:
        print(
            f"Error occurred while training {model_class.__name__}: {str(e)}")
        return float('-inf')


def perform_hyperparameter_search():
    """
    Perform hyperparameter search for each architecture and save results.
    """
    for arch_name, arch_class in architectures.items():
        print(f"Starting hyperparameter search for {arch_name}")
        study = optuna.create_study(direction='maximize')
        callback = SaveBestModel(arch_name)
        study.optimize(lambda trial: objective(
            trial, arch_class, callback), n_trials=50)

        print(f"Best trial for {arch_name}:")
        trial = study.best_trial
        print(f"  Value: {trial.value}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")

        best_model = torch.load(f"dcaiti_2024/extra/models/best_{arch_name}.pth")
        learn = Learner(dls, best_model, metrics=accuracy)
        test_probas, test_targets, test_preds = learn.get_preds(
            dl=test_dl, with_decoded=True)
        test_accuracy = skm.accuracy_score(test_targets, test_preds)

        print(f"Test accuracy for {arch_name}: {test_accuracy:.4f}")

        with open("dcaiti_2024/extra//hyperparameter_search_results.txt", "a") as f:
            f.write(f"Architecture: {arch_name}\n")
            f.write(f"Best validation accuracy: {trial.value:.4f}\n")
            f.write("Best hyperparameters:\n")
            for key, value in trial.params.items():
                f.write(f"  {key}: {value}\n")
            f.write(f"Test accuracy: {test_accuracy:.4f}\n\n")

    print("Hyperparameter search completed. Results saved in hyperparameter_search_results.txt")


perform_hyperparameter_search()
