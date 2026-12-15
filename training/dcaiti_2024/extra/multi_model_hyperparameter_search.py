import numpy as np
import sklearn.metrics as skm
import yaml
from fastai.basics import *
from fastai.callback.tracker import EarlyStoppingCallback
from tsai.all import *


# Load configuration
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


def train_and_evaluate_model(arch, k, dls, test_dl):
    """
    Train and evaluate a single model architecture.

    Args:
        arch (class): The model architecture class.
        k (dict): Additional keyword arguments for model creation.
        dls (DataLoaders): DataLoaders for training and validation.
        test_dl (DataLoader): DataLoader for test data.

    Returns:
        None
    """
    try:
        model = create_model(arch, dls=dls, **k)
        print(model.__class__.__name__)
        learn = Learner(dls, model, metrics=accuracy, cbs=[
                        EarlyStoppingCallback(monitor='valid_loss', patience=10)])
        learn.fit_one_cycle(50, 1e-3)

        next(iter(test_dl))

        test_probas, test_targets, test_preds = learn.get_preds(
            dl=test_dl, with_decoded=True, save_preds=None, save_targs=None)
        result_path = f"dcaiti_2024/extra/reg_tsai.txt"
        print(f"Test accuracy {model.__class__.__name__}: {skm.accuracy_score(test_targets, test_preds):10.4f}", file=open(
            result_path, "a"))
    except Exception as e:
        error_message = f"Error occurred while training {arch.__name__}: {str(e)}"
        print(error_message)


# Define the architectures to use
archs = [(MLP, {}), (gMLP, {}), (GRUPlus, {}), (LSTMPlus, {}), (RNNPlus, {}), (GRUAttention, {}), (LSTMAttention, {}), (RNNAttention, {}),
         (TSSequencerPlus, {}), (ResNetPlus, {}), (xresnet1d50_deeperplus, {}
                                                   ), (InceptionTime, {}), (InceptionTimePlus, {}), (XceptionTimePlus, {}),
         (OmniScaleCNN, {}), (XCMPlus, {}), (TST, {}), (TSTPlus, {}), (GRU,
                                                                       {}), (LSTM, {}), (RNN, {}), (FCN, {}), (FCNPlus, {}), (ResNet, {}),
         (xresnet1d50_deeper, {}), (ResCNN, {}), (TCN, {}), (XceptionTime, {}
                                                             ), (TSiTPlus, {}), (LSTM_FCN, {}), (RNN_FCN, {}), (GRU_FCNPlus, {}),
         (LSTM_FCNPlus, {}), (RNN_FCNPlus, {}), (LSTM_FCNPlus, {}), (TransformerGRUPlus, {
         }), (TransformerLSTMPlus, {}), (TransformerRNNPlus, {}),
         (ConvTranPlus, {})]

# Train and evaluate all architectures
for i, (arch, k) in enumerate(archs):
    train_and_evaluate_model(arch, k, dls, test_dl)
