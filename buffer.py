import attridict
import numpy as np
import torch


class ReplayBuffer:
    """Ring buffer of environment steps, one row per observation (DreamerV3 layout).

    Row t holds the observation o_t together with the transition that produced it:
        observations[t] = o_t
        actions[t]      = a_{t-1}, the action that led to o_t (zeros if isFirst)
        rewards[t]      = reward of (o_{t-1}, a_{t-1})       (0 if isFirst)
        terminated[t]   = o_t is a true terminal state
        truncated[t]    = o_t is the last observation because of a time limit
        isFirst[t]      = o_t is the first observation of an episode (returned by reset)

    Every episode therefore contributes a reset row plus one row per env step, including its final observation.
    """
    def __init__(self, observationShape, actionSize, config, device):
        self.config     = config
        self.device     = device
        self.capacity   = int(self.config.capacity)

        self.observations   = np.empty((self.capacity, *observationShape),  dtype=np.float32)
        self.actions        = np.empty((self.capacity, actionSize),         dtype=np.float32)
        self.rewards        = np.empty((self.capacity,),                    dtype=np.float32)
        self.terminated     = np.empty((self.capacity,),                    dtype=np.float32)
        self.truncated      = np.empty((self.capacity,),                    dtype=np.float32)
        self.isFirst        = np.empty((self.capacity,),                    dtype=np.float32)

        self.bufferIndex    = 0
        self.full           = False

    def __len__(self):
        return self.capacity if self.full else self.bufferIndex

    def add(self, observation, action, reward, terminated, truncated, isFirst):
        self.observations[self.bufferIndex] = observation
        self.actions[self.bufferIndex]      = action
        self.rewards[self.bufferIndex]      = reward
        self.terminated[self.bufferIndex]   = terminated
        self.truncated[self.bufferIndex]    = truncated
        self.isFirst[self.bufferIndex]      = isFirst

        self.bufferIndex = (self.bufferIndex + 1) % self.capacity
        self.full = self.full or self.bufferIndex == 0

    def sample(self, batchSize, sequenceLength):
        """Returns batchSize sequences of sequenceLength consecutive rows, shapes (batchSize, sequenceLength, ...).

        Sequences never cross the write position, so they never join the newest data to the oldest. They may span
        several episodes: the isFirst flag marks where a new episode starts.
        """
        assert len(self) >= sequenceLength, "not enough data in the buffer to sample"
        if self.full:
            # Start offsets are counted from the oldest row (bufferIndex) so that the sequence stays in chronological order.
            startIndex = (self.bufferIndex + np.random.randint(0, self.capacity - sequenceLength + 1, batchSize)) % self.capacity
        else:
            startIndex = np.random.randint(0, self.bufferIndex - sequenceLength + 1, batchSize)
        sampleIndex = (startIndex.reshape(-1, 1) + np.arange(sequenceLength).reshape(1, -1)) % self.capacity

        sample = attridict({
            "observations"  : torch.as_tensor(self.observations[sampleIndex],   device=self.device),
            "actions"       : torch.as_tensor(self.actions[sampleIndex],        device=self.device),
            "rewards"       : torch.as_tensor(self.rewards[sampleIndex],        device=self.device),
            "terminated"    : torch.as_tensor(self.terminated[sampleIndex],     device=self.device),
            "truncated"     : torch.as_tensor(self.truncated[sampleIndex],      device=self.device),
            "isFirst"       : torch.as_tensor(self.isFirst[sampleIndex],        device=self.device)})
        return sample
