import torch.nn as nn
import torch
from torch import optim
import numpy as np
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import math

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# get data

# Normalise data (https://nextjournal.com/gkoehler/pytorch-mnist)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

trainSet = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

testSet = datasets.MNIST(root='./data', train=False, download=True, transform=transform)


# get inital 20 data points

def get_init_dataSets(numTrainPoints=20, numValPoints=100):
    classDict = {i: [] for i in range(10)}

    for d in trainSet:
        # d[0] -> image
        # d[1] -> label
        classDict[d[1]].append(d)

    numTrainPerClass = numTrainPoints // 10
    numValPerClass = numValPoints // 10

    initTrainingSet = []
    validationSet = []
    poolSet = []

    finalIndexTrainingSet = numTrainPerClass
    finalIndexValSet = numTrainPerClass + numValPerClass

    # Shuffle all indices for each class
    # Take 2*10 for the initial training set
    # Take the next 10*10 for the validation set
    # Take the rest for the pool set
    for i in range(10):
        np.random.shuffle(classDict[i])

        initTrainingSet.extend(classDict[i][:finalIndexTrainingSet])
        validationSet.extend(classDict[i][finalIndexTrainingSet:finalIndexValSet])
        poolSet.extend(classDict[i][finalIndexValSet:])

    return initTrainingSet, validationSet, poolSet


# Frozen CNN
# All frozen except for last layer
class FrozenCNN(nn.Module):
    def __init__(self, dropoutProb1=0.25, dropoutProb2=0.5):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, 4)
        self.conv2 = nn.Conv2d(32, 32, 4)
        self.pool = nn.MaxPool2d(2)

        self.dropout1 = nn.Dropout(dropoutProb1)
        self.dropout2 = nn.Dropout(dropoutProb2)

        self.dense1 = nn.Linear(11 * 11 * 32, 128)
        self.dense2 = nn.Linear(128, 10)

    def extract_features(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout1(x)
        x = x.view(-1, 11 * 11 * 32)
        x = self.dense1(x)
        x = F.relu(x)
        return x

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout1(x)
        x = x.view(-1, 11 * 11 * 32)
        x = self.dense1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.dense2(x)

        return x


class AnalyticInference:
    def __init__(self):
        pass

    def train(self, phiX, Y, sigma=1, s=1):
        xT = phiX.t()

        phiXTphiX = xT @ phiX

        inverseVar = (1 / sigma ** 2) * phiXTphiX + torch.eye(phiX.shape[1]) * (1 / s ** 2)
        var = torch.inverse(inverseVar)

        mean = (1 / sigma ** 2) * (var @ xT @ Y)
        return mean, var

    def forward(self, mean, var, input, sigma=1):
        predMean = input @ mean

        # too big to fit in memory but diagonal so can just sum each row
        diag = torch.sum((input @ var) * input, dim=1)
        return input @ mean, sigma ** 2 + diag


class MFVI:
    def __init__(self):
        pass

    def train(self, phiX, Y, sigma=1, s=1):
        numIterations = 5000

        numSamples, numFeatures = phiX.shape
        _, numClasses = Y.shape

        # Prior mean is set to all zeros.
        # Second dimension must match phiX and the first must match Y
        # This matrix will be updated during learning
        M = torch.zeros(numClasses, numFeatures, requires_grad=True)
        # The next variable to do is S. We will optimise log(s) so as to ensure that s always remains >=0
        # We can also initialise it to all 0s. i.e. s = 1
        logS = torch.zeros(numClasses, numFeatures, requires_grad=True)

        # Adam optimiser again
        # Ensures only M and log_S are updated during training
        # Learning rate has been found through experimentation
        optimizer = optim.Adam([M, logS], lr=0.01)

        # Main function loop

        for iter in range(numIterations):
            optimizer.zero_grad()

            # First we shall calculate the expected log lik
            # This is made up of two terms
            # Term one is the mean squared difference in the output and target
            sumSquaredError = torch.sum((Y - phiX @ M.t()) ** 2)

            phiXSquared = phiX ** 2
            S = torch.exp(logS)
            SSquared = S ** 2

            # We have to sum over phiXsquared and the diagonal values of SSquared.
            # Dimensions of phi is dim0 = data points and dim1= features.
            # Want to sum over the data points
            phiXSquaredSum = torch.sum(phiXSquared, dim=0)

            # Now we do the same for SSQuared
            SSquaredSum = torch.sum(SSquared, dim=0)

            expLogLik = sumSquaredError + torch.sum(phiXSquaredSum * SSquaredSum)
            # we want to maximise it
            expLogLik = -expLogLik * (1 / (2 * (sigma ** 2)))

            # Next we compute the KL
            # Have to go through each elem and sum over all dimensions
            KL = torch.sum((1 / s ** 2) * SSquared + (1 / s ** 2) * (M ** 2) - 1 + torch.log((s ** 2) / SSquared))
            KL = KL / 2

            ELBO = expLogLik - KL

            loss = -ELBO
            loss.backward()
            optimizer.step()

            if iter % 200 == 0:
                print(f"Iteration {iter + 1}/{numIterations}, ELBO: {ELBO.item():.4f}")

        M = M.detach()
        logS = logS.detach()
        S = torch.exp(logS)

        return M, S

    def forward(self, mean, var, input, sigma=1):
        noise = sigma ** 2

        # This is the variance for each input.
        # Variance is in shape number of datapoints x number of features
        predVar = noise + input ** 2 @ (var ** 2).t()
        # variance must be a single val per datapoint, adding up the uncertaincy over each class

        return input @ mean.t(), torch.sum(predVar, dim=1)


def get_features_and_onehot(model, data):
    dataLoader = DataLoader(data, batch_size=128, shuffle=False)

    allFeatures = []
    allOneHot = []
    model.eval()

    with torch.no_grad():
        for inputs, labels in dataLoader:
            features = model.extract_features(inputs)
            features = F.normalize(features, p=2, dim=1)
            features = torch.cat([features, torch.ones(features.size(0), 1)], dim=1)
            onehot = F.one_hot(labels, 10).float()

            allFeatures.append(features)
            allOneHot.append(onehot)

    allFeatures = torch.cat(allFeatures)
    allOneHot = torch.cat(allOneHot)

    return allFeatures, allOneHot


def get_rmse(outputs, targets):
    mse = torch.mean((outputs - targets) ** 2)
    rmse = torch.sqrt(mse)
    return rmse


def train_model(model, trainingSet, weightDecay=1e-4):
    model.train()
    learningRate = 1e-3
    optimizer = optim.Adam(model.parameters(), lr=learningRate, weight_decay=weightDecay)
    lossFunc = nn.CrossEntropyLoss()
    numEpochs = 50

    model = model.to(device)
    trainLoader = DataLoader(trainingSet, batch_size=128, shuffle=True)

    for epoch in range(numEpochs):
        for inputs, labels in trainLoader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            output = model(inputs)

            loss = lossFunc(output, labels)
            loss.backward()

            optimizer.step()

    return model


def getTop10DataPoints(variances):
    indices = torch.topk(variances, 10).indices
    return sorted(indices.tolist(), reverse=True)


def get_accuracy(outputs, targets):
    pred = outputs.argmax(dim=1)
    correct = targets.argmax(dim=1)
    return (pred == correct).float().mean().item() * 100


def run_tests():
    seeds = [42, 132, 999]
    methods = ["mfvi", "analytic"]

    for method in methods:

        print(f"METHOD: {method.upper()}")

        for expNum, seed in enumerate(seeds):
            print(f"\nExperiment Number: {expNum + 1}, Seed: {seed}")

            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            trainingSet, validationSet, poolSet = get_init_dataSets()

            totalAcquired = len(trainingSet)

            for i in range(100):

                frozenCNN = FrozenCNN()
                frozenCNN.to(device)

                frozenCNN = train_model(frozenCNN, trainingSet)
                frozenCNN.eval()

                featureTrain, targetTrain = get_features_and_onehot(frozenCNN, trainingSet)

                featureTest, targetTest = get_features_and_onehot(frozenCNN, testSet)
                featurePool, targetPool = get_features_and_onehot(frozenCNN, poolSet)

                if method == "analytic":

                    model = AnalyticInference()
                    mean, var = model.train(featureTrain, targetTrain)
                    outputTest, x = model.forward(mean, var, featureTest)
                    y, variances = model.forward(mean, var, featurePool)
                else:
                    model = MFVI()
                    M, S = model.train(featureTrain, targetTrain)
                    outputTest, x = model.forward(M, S, featureTest)
                    y, variances = model.forward(M, S, featurePool)

                # calculate the rmse

                rmse = get_rmse(outputTest, targetTest)
                accuracy = get_accuracy(outputTest, targetTest)
                print(f"Acquired: {totalAcquired}, RMSE: {rmse}, Accuracy: {accuracy}%")
                # get the 10 points with the highest variance. this is the indices

                top10Points = getTop10DataPoints(variances)
                for idx in top10Points:
                    item = poolSet.pop(idx)
                    trainingSet.append(item)

                totalAcquired += 10


run_tests()