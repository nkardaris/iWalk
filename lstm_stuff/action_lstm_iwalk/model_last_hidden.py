import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

def my_softmax(x):
    x = torch.exp(x)
    sum_batch = torch.sum(x, 1, keepdim=True)
    #print sum_batch
    x_soft = torch.div(x,sum_batch)
    return x_soft

class LSTMPredictor(nn.Module):
    def __init__(self, features_dim, hidden_dim, num_classes, max_length,  batch_size):
        super(LSTMPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = 2
        self.num_classes = num_classes
        self.max_length = max_length
        self.batch_size = batch_size
        self.fc1_size = 1
        self.fc1a_size = 1

        #self.hidden = self.init_hidden(self.batch_size)

        #self.fc1 = nn.Linear(features_dim, hidden_dim * self.fc1_size)
        #self.fc1_batch = nn.BatchNorm1d(hidden_dim * self.fc1_size, eps=0.001, momentum=0.99).cuda()
        #self.fc1_rest = nn.Sequential(nn.ReLU(), nn.Dropout(p=0.7))
        self.fc1a = nn.Linear(features_dim * self.fc1_size, self.fc1a_size)
        self.fc1a_rest = nn.Tanh()
        ##self.fc1a_batch = nn.BatchNorm1d(self.fc1a_size, eps=0.001, momentum=0.99).cuda()
        ##self.fc1a_rest = nn.Sequential(nn.ReLU(), nn.Dropout(p=0.7))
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
        #att_seq = self.fc1(sequence)
        #att_seq = att_seq.view(-1, self.hidden_dim * self.fc1_size)
        #att_seq = self.fc1_batch(att_seq)
        #att_seq = att_seq.view(-1, self.max_length, self.hidden_dim * self.fc1_size)
        #att_seq = self.fc1_rest(att_seq)
        #FC2
        #att_seq = self.fc1a(att_seq)
        #att_seq = att_seq.view(-1, self.fc1a_size)
        #att_seq = self.fc1a_batch(att_seq)
        #att_seq = att_seq.view(-1, self.max_length, self.fc1a_size)
        #att_seq = self.fc1a_rest(att_seq)
        #att_seq = my_softmax(att_seq)
        #if torch.isnan(att_seq.max()):
        #    asd=0

        # LSTM
        sequence_in = sequence
        sequence = pack_padded_sequence(sequence, length, batch_first=True)
        lstm_out, (h_n, c_n) = self.lstm(sequence)
        lstm_out, input_sizes = pad_packed_sequence(lstm_out, batch_first=True, total_length=self.max_length)
        #lstm_out = sequence
        #lstm_out = lstm_out.contiguous()
        #lstm_out = lstm_out.view(-1,self.hidden_dim)
        #lstm_out = self.lstm_batch(lstm_out)
        #lstm_out = lstm_out.view(-1,self.max_length,self.hidden_dim)
        # x =  self.dropout(h_n[-1,:])
        #
        #att_seq = self.fc1a(sequence_in)
        #att_seq = att_seq.view(-1, self.fc1a_size)
        #att_seq = self.fc1a_batch(att_seq)
        #att_seq = att_seq.view(-1, self.max_length, self.fc1a_size)
        ##att_seq = self.fc1a_rest(att_seq)
        #att_seq1 = att_seq
        #att_seq = my_softmax(att_seq)
        #if torch.isnan(att_seq.max()):
        #    asd=0
        #
        #output = torch.mul(1+att_seq, lstm_out)
        #output = torch.mean(output, 1)
        #(output, tmp) = torch.max(lstm_out, 1)
        #output = self.dropout(output)
        #output = self.fc2(output)
        #
        h_n = h_n[1,:,:]
        h_n = torch.squeeze(h_n)
        x = self.dropout(h_n)
        ###x = self.dropout(lstm_out)
        # output = self.fc2(torch.mean(lstm_out, 1))
        output = self.fc2(x)
        #output = output[:,-1,:]
        ###output = torch.mul(1+att_seq, output)
        ###output = torch.mean(output, 1)
        ##(output, tmp) = torch.max(output, 1)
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