import torch
import torch.nn as nn

class Car_brain(nn.Module):

    def __init__(self, nn_structure):
        super(Car_brain, self).__init__()

        self.layers = nn.Sequential()
        for idx_nn in range(len(nn_structure) - 1):

            self.layers.append(nn.Linear(nn_structure[idx_nn], nn_structure[idx_nn + 1]))

            self.layers.append(nn.Tanh())

        self.turn_layer = nn.Linear(nn_structure[-1], 1)
        self.move_layer = nn.Linear(nn_structure[-1], 1)


    def forward(self, x):

        x = self.layers(x)

        turn = torch.tanh(self.turn_layer(x))
        move = torch.tanh(self.move_layer(x))

        return move, turn
