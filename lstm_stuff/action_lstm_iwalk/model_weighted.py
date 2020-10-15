import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class LSTMPredictor(nn.Module):
    def __init__(self, features_dim, hidden_dim, num_classes, max_length,  batch_size):
        super(LSTMPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = 2
        self.num_classes = num_classes
        self.max_length = max_length
        self.batch_size = batch_size
        #self.fc1_size = 4
        #self.fc1a_size = 2

        #self.hidden = self.init_hidden(self.batch_size)

        #self.fc1 = nn.Linear(features_dim, hidden_dim * self.fc1_size)
        #self.fc1_batch = nn.BatchNorm1d(hidden_dim * self.fc1_size, eps=0.001, momentum=0.99).cuda()
        #self.fc1_rest = nn.Sequential(nn.ReLU(), nn.Dropout(p=0.7))
        #self.fc1a = nn.Linear(features_dim, hidden_dim * self.fc1a_size)
        #self.fc1a_batch = nn.BatchNorm1d(hidden_dim * self.fc1a_size, eps=0.001, momentum=0.99).cuda()
        #self.fc1a_rest = nn.Sequential(nn.ReLU(), nn.Dropout(p=0.7))
        # The LSTM takes word embeddings as inputs, and outputs hidden states
        # with dimensionality hidden_dim.
        #
        self.lstm = nn.LSTM(features_dim, hidden_dim, num_layers=self.num_layers,
                            batch_first=True, dropout=0.7)
        #
        # self.lstm = nn.LSTM(features_dim, hidden_dim, num_layers=1, batch_first=True)
        #self.lstm_batch = nn.BatchNorm1d(hidden_dim, eps=0.001, momentum=0.99)
        self.dropout = nn.Dropout(p=0.7)
        self.softmax = torch.nn.Softmax()
        # The linear layer that maps from hidden state space to tag space
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        # self.softmax = torch.nn.Softmax
        self.wFC = nn.Linear(max_length,1)

        # print("Initializing network parameters")
        # for p in self.lstm.parameters():
        #     # p.data.normal_(0.0, 0.1)
        #     p.data.zero_()
        # # for p in self.fc1.parameters():
        # #     p.data.normal_(0.0, 0.1)
        # for p in self.fc2.parameters():
        #     # p.data.normal_(0.0, 0.1)
        #     p.data.zero_()

    def init_hidden(self, batch_size):
        # Before we've done anything, we dont have any hidden state.
        # Refer to the Pytorch documentation to see exactly
        # why they have this dimensionality.
        # The axes semantics are (num_layers, minibatch_size, hidden_dim)
        return (torch.zeros(self.num_layers, batch_size, self.hidden_dim).cuda(),
        torch.zeros(self.num_layers, batch_size, self.hidden_dim).cuda())

    def forward(self, sequence, length):

        #FC1
        #sequence = self.fc1(sequence)
        #sequence = sequence.view(-1, self.hidden_dim * self.fc1_size)
        #sequence = self.fc1_batch(sequence)
        #sequence = sequence.view(-1, self.max_length, self.hidden_dim * self.fc1_size)
        #sequence = self.fc1_rest(sequence)
        #FC2
        #sequence = self.fc1a(sequence)
        #sequence = sequence.view(-1, self.hidden_dim * self.fc1a_size)
        #sequence = self.fc1a_batch(sequence)
        #sequence = sequence.view(-1, self.max_length, self.hidden_dim * self.fc1a_size)
        #sequence = self.fc1a_rest(sequence)
        # LSTM
        sequence = pack_padded_sequence(sequence, length, batch_first=True)
        lstm_out, (h_n, c_n) = self.lstm(sequence)
        lstm_out, input_sizes = pad_packed_sequence(lstm_out, batch_first=True, total_length=self.max_length)
        #lstm_out = sequence
        #lstm_out = lstm_out.contiguous()
        #lstm_out = lstm_out.view(-1,self.hidden_dim)
        #lstm_out = self.lstm_batch(lstm_out)
        #lstm_out = lstm_out.view(-1,self.max_length,self.hidden_dim)
        # x =  self.dropout(h_n[-1,:])
        ###output = lstm_out.permute(0, 2, 1)
        ###output = self.wFC(output)
        ###output = output.permute(0, 2, 1)
        ###output = output.squeeze()
        ###output = self.dropout(output)
        ###output = self.fc2(output)
        x = self.dropout(lstm_out)
        # output = self.fc2(torch.mean(lstm_out, 1))
        output = self.fc2(x)
        output = output.permute(0,2,1)
        output = self.wFC(output)
        output = output.permute(0,2,1)
        output = output.squeeze()
        #output = output[:,-1,:]
        #output = torch.mean(output, 1)
        # print(sequence,x,output, self.fc2(lstm_out))
        return output

    # def forward(self, sequence):
    #     steps = sequence.data.shape[1]
    #     for i in range(steps):
    #         input = sequence[:,i,:].unsqueeze(1)
    #
    #         if i == 0:
    #             lstm_out, (hidden, state) = self.lstm(input)
    #         else:
    #             lstm_out, (hidden, state) = self.lstm(input, (hidden, state))
    #     x = (hidden[-1,:])
    #     output = self.fc2(x)
    #     return output