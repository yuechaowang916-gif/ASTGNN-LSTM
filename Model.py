import torch
import torch.nn as nn
import torch.optim as optim
import dgl
from dgl.nn import GATConv
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import euclidean_distances

def load_data("C:\Users\.."):
    data = pd.read_csv(file_path)
    features = ['SFC_PAR_TOT', 'SFC_SW_DWN', 'KT', 'T', 'WS', 'PRECTOTCORR', 'RH', 'PS']
    X = data[features].values
    y = data['energy_generation'].values
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
    train_size = int(0.8 * len(X_normalized))
    X_train, X_test = X_normalized[:train_size], X_normalized[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    return X_train, X_test, y_train, y_test

def construct_graph_correlation(X, threshold=0.8):
    num_regions = X.shape[1]
    corr_matrix = np.corrcoef(X.reshape(-1, X.shape[1]).T)
    adjacency_matrix = np.where(corr_matrix > threshold, 1, 0)
    g = dgl.from_scipy(adjacency_matrix)
    return g

class ASTGNN_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_heads, num_layers, num_lstm_layers, dropout_rate=0.5):
        super(ASTGNN_LSTM, self).__init__()
        self.gat_layers = nn.ModuleList([GATConv(input_size, hidden_size, num_heads) for _ in range(24)])
        self.dropout_gat = nn.Dropout(p=dropout_rate)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers=num_lstm_layers, batch_first=True)
        self.dropout_lstm = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, g, x, h):
        for gat_layer in self.gat_layers:
            x = gat_layer(g, x)
            x = self.dropout_gat(x)
        lstm_out, (h_n, c_n) = self.lstm(x.view(1, -1, x.shape[0]), h)
        lstm_out = self.dropout_lstm(lstm_out)
        out = self.fc(lstm_out[-1])
        return out, (h_n, c_n)

def train_model_with_l2(model, g, X_train, y_train, epochs=200, lr=0.001, weight_decay=0.0001):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    h0 = torch.zeros(1, X_train.shape[0], model.lstm.hidden_size).to(device)
    c0 = torch.zeros(1, X_train.shape[0], model.lstm.hidden_size).to(device)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output, (hn, cn) = model(g, X_train, (h0, c0))
        loss = criterion(output.squeeze(), y_train)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
    return model

def evaluate_model(model, g, X_test, y_test):
    model.eval()
    h0 = torch.zeros(1, X_test.shape[0], model.lstm.hidden_size).to(device)
    c0 = torch.zeros(1, X_test.shape[0], model.lstm.hidden_size).to(device)
    with torch.no_grad():
        output, _ = model(g, X_test, (h0, c0))
    output = output.squeeze().cpu().numpy()
    mape = np.mean(np.abs((y_test - output) / y_test)) * 100
    print(f'MAPE: {mape:.4f}')
    mae = mean_absolute_error(y_test, output)
    print(f'Mean Absolute Error (MAE): {mae:.4f}')
    rmse = np.sqrt(mean_squared_error(y_test, output))
    print(f'Root Mean Squared Error (RMSE): {rmse:.4f}')
    r2 = r2_score(y_test, output)
    print(f'R-squared (R²): {r2:.4f}')
    plt.plot(output, label='Predicted')
    plt.plot(y_test, label='Actual')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    file_path = 'path_to_your_data.csv'  # Replace with the actual data file path
    X_train, X_test, y_train, y_test = load_data(file_path)
    graph = construct_graph_correlation(X_train)
    input_size = 9
    hidden_size = 64
    num_heads = 4
    num_layers = 24
    num_lstm_layers = 24
    dropout_rate = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ASTGNN_LSTM(input_size, hidden_size, num_heads, num_layers, num_lstm_layers, dropout_rate).to(device)
    model = train_model_with_l2(model, graph, X_train, y_train)
    evaluate_model(model, graph, X_test, y_test)
