import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.network(x)


class DQNPager:
    def __init__(self, capacity, page_range):

        self.capacity = capacity
        self.page_range = page_range
        self.state_size = capacity
        self.action_size = capacity

        self.model = DQN(self.state_size, self.action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()

        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

    def get_state(self, memory):
        state = memory.copy()
        while len(state) < self.capacity:
            state.append(-1)
        return torch.FloatTensor(state)

    def choose_action(self, state, memory):

        if random.random() < self.epsilon:
            return random.randint(0, len(memory)-1)

        with torch.no_grad():
            q_values = self.model(state)
            return torch.argmax(q_values[:len(memory)]).item()

    def train(self, workload, episodes=200):

        for _ in range(episodes):

            memory = []

            for page in workload:

                state = self.get_state(memory)

                if page not in memory:

                    reward = -5

                    if len(memory) < self.capacity:
                        memory.append(page)
                        continue

                    action = self.choose_action(state, memory)
                    old_page = memory[action]
                    memory[action] = page

                else:
                    reward = 1
                    continue

                next_state = self.get_state(memory)

                target = reward + self.gamma * torch.max(self.model(next_state)).item()

                current_q = self.model(state)[action]

                loss = self.criterion(current_q, torch.tensor(target))

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

    def evaluate(self, workload):

        memory = []
        faults = 0

        for page in workload:

            state = self.get_state(memory)

            if page not in memory:
                faults += 1

                if len(memory) < self.capacity:
                    memory.append(page)
                else:
                    action = self.choose_action(state, memory)
                    memory[action] = page

        return faults