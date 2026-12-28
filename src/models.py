"""MLP, CNN, LSTM, CNN+LSTM 모델. 출력은 t분에 호출이 올 확률."""
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def _head(x, dropout, l2):
    x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(1, activation='sigmoid', dtype='float32')(x)


def build_mlp(L, C, dropout=0.2, l2=1e-4):
    inp = keras.Input((L, C))
    x = layers.Flatten()(inp)
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(l2))(x)
    return keras.Model(inp, _head(x, dropout, l2), name='MLP')


def build_cnn(L, C, dropout=0.2, l2=1e-4):
    inp = keras.Input((L, C))
    x = layers.Conv1D(32, 5, padding='same', activation='relu')(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 5, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inp, _head(x, dropout, l2), name='CNN')


def build_lstm(L, C, units=64, dropout=0.2, l2=1e-4):
    inp = keras.Input((L, C))
    x = layers.LSTM(units)(inp)
    return keras.Model(inp, _head(x, dropout, l2), name='LSTM')


def build_cnn_lstm(L, C, units=64, dropout=0.2, l2=1e-4):
    inp = keras.Input((L, C))
    x = layers.Conv1D(32, 5, padding='same', activation='relu')(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.LSTM(units)(x)
    return keras.Model(inp, _head(x, dropout, l2), name='CNN_LSTM')


BUILDERS = {'MLP': build_mlp, 'CNN': build_cnn, 'LSTM': build_lstm, 'CNN_LSTM': build_cnn_lstm}
