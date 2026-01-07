import torch.nn as nn
import torch
from torch import optim
import numpy as np
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Build a baysian NN

class BayesianCNN(nn.Module):
  def __init__(self, dropoutProb1=0.25, dropoutProb2=0.5):
    super().__init__()

    #CNNs with 32 convolutional kernals and a 4x4 kernal size
    self.conv1 = nn.Conv2d(1,32,4)
    self.conv2 = nn.Conv2d(32,32,4)
    self.pool = nn.MaxPool2d(2)

    #Dropout layers using dropout probabilities 0.25 and 0.5 as default values
    self.dropout1 = nn.Dropout(dropoutProb1)
    self.dropout2 = nn.Dropout(dropoutProb2)


    # MNIST Image Dimenion = 28x28 pixels
    # After applying a single 4x4 filter -> 25x25 pixels
    # 32 Filters. Output from conv1 = 25x25x32pixels
    # After second conv2  22 22 3 2
    #Pooling leads to 22/2 x 22/2 x 32
    self.dense1 = nn.Linear(11*11*32,128)
    self.dense2 = nn.Linear(128,10)


    #32 conv kernalsm 4x4 kernal size, 2x2 pooling, dense has 128 nuits,dropout prob 0.25 and 0.5

  def forward(self, x):
    #conv,relu,conv,relu,max,pooling,dropout,dense,relu,dropout,dense,softmax

    x = self.conv1(x)
    x = F.relu(x)
    x = self.conv2(x)
    x = F.relu(x)
    x = self.pool(x)
    x = self.dropout1(x)
    x = x.view(-1, 11*11*32)
    x = self.dense1(x)
    x = F.relu(x)
    x = self.dropout2(x)
    x = self.dense2(x)

    return x

  def extract_features(self, x):
    #conv,relu,conv,relu,max,pooling,dropout,dense,relu,dropout,dense,softmax

    x = self.conv1(x)
    x = F.relu(x)
    x = self.conv2(x)
    x = F.relu(x)
    x = self.pool(x)
    x = self.dropout1(x)
    x = x.view(-1, 11*11*32)
    x = self.dense1(x)
    x = F.relu(x)

    return x




#get data

#Normalise data (https://nextjournal.com/gkoehler/pytorch-mnist)
transform = transforms.Compose([
          transforms.ToTensor(),
          transforms.Normalize((0.1307,), (0.3081,))
  ])


trainSet = datasets.MNIST(root='./data', train=True, download=True,transform=transform)

testSet = datasets.MNIST(root='./data', train=False, download=True,transform=transform)


#get inital 20 data points

def get_init_dataSets(numTrainPoints = 20, numValPoints = 100):
  classDict = {i : [] for i in range(10)}

  for d in trainSet:

    #d[0] -> image
    #d[1] -> label
    classDict[d[1]].append(d)


  numTrainPerClass = numTrainPoints//10
  numValPerClass = numValPoints//10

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


  return initTrainingSet,validationSet, poolSet




def train_model(model,trainingSet, weightDecay = 1e-4):
  model.train()
  learningRate = 1e-3
  optimizer = optim.Adam(model.parameters(), lr=learningRate, weight_decay=weightDecay)
  lossFunc = nn.CrossEntropyLoss()
  numEpochs = 50

  model = model.to(device)

  trainLoader = DataLoader(trainingSet, batch_size=128, shuffle=True)

  # Input Dim -> (batch_size, 1, 28, 28)
  # Label Dim -> (batch_size, )

  for epoch in range(numEpochs):
    for inputs,labels in trainLoader:
      inputs = inputs.to(device)
      labels = labels.to(device)

      optimizer.zero_grad()

      output = model(inputs)

      loss = lossFunc(output,labels)
      loss.backward()

      optimizer.step()

  return model


# Return accuracy on the test set
def test_model(model, testSet):
  model.train()
  correctPredictions = 0

  numMonteCarloSamples = 100

  model = model.to(device)

  testLoader = DataLoader(testSet, batch_size=128, shuffle=False)
  with torch.no_grad():

    # Input Dim -> (batch_size, 1, 28, 28)
    # Label Dim -> (batch_size, )
    for inputs,labels in testLoader:

      inputs = inputs.to(device)
      labels = labels.to(device)
      forwardPassProbabilities = []

      # Run multiple forward passes for MC approx
      for _ in range(numMonteCarloSamples):
        outputs = model(inputs)

        # Softmax Dim -> (batch_size, 10)
        softmax = F.softmax(outputs,dim=1)
        forwardPassProbabilities.append(softmax)

      # torch.stack(forwardPassProbabilities) Dim -> (numMCSamples, batch_size, 10)
      # averageProbabilities Dim -> (batch_size, 10)
      averageProbabilities = torch.stack(forwardPassProbabilities).mean(dim=0)

      #predictedLabels Dim -> (batch_size,)
      predictedLabels = averageProbabilities.argmax(dim=1)

      correctPredictions += (predictedLabels == labels).float().sum().item()

  accuracy = 100 * correctPredictions / len(testSet)
  print(accuracy)
  return accuracy



#shuffle

def BALD(samples):

  #Entropy of all samples
  entropy = MAX_ENTROPY(samples)

  #Entropy per sample
  entropyPerSample = -torch.sum(samples * torch.log(samples + 1e-11), dim = 2)
  averageEntropy = entropyPerSample.mean(dim=0)


  return entropy-averageEntropy


def MAX_ENTROPY(samples):
  # samples Dim -> (numMonteCarloSamples, Batch_Size, 10)
  averageOfSamples = samples.mean(dim = 0)
  # negEntropyPerClass Dim -> (Batch_Size, 10)
  negEntropyPerClass = averageOfSamples*torch.log(averageOfSamples + 1e-11)
  return -torch.sum(negEntropyPerClass, dim = 1)

def VARIATION_RATIOS(samples):

  T, B, C = samples.shape
  predictions = samples.argmax(dim=2)

  allVoteCount = torch.zeros(B, C, device=samples.device, dtype=torch.long)
  allVoteCount.scatter_add_(1, predictions.transpose(0, 1), torch.ones(B, T, device=samples.device, dtype=torch.long))
  return 1.0 - (allVoteCount.max(dim=1).values.float() / T)


def MSD(samples):

  mean = samples.mean(dim = 0)
  squareOfMean = mean**2
  meanOfSquare = (samples**2).mean(dim=0)

  var = meanOfSquare - squareOfMean
  var = torch.clamp(var,1e-13)

  std = torch.sqrt(var)

  return std.mean(dim=1)


def RANDOM(samples):
  batchSize = samples.size(1)
  tensor = torch.empty(batchSize, device=samples.device)
  return tensor.uniform_()


def getTop10DataPoints(acquisitionFunc, model, poolSet):

  # Step 1 -> Score all the points
  # Step 2 -> Return the 10 indices representing the highest scoring points

  numMonteCarloSamples = 100
  batchSize = 128


  indicesShuffled = torch.randperm(len(poolSet)).tolist()

  poolSetShuffled = [poolSet[i] for i in indicesShuffled]
  poolLoader = DataLoader(poolSetShuffled, batchSize, shuffle=False)

  totalScores = []

  model.train()
  model = model.to(device)

  with torch.no_grad():
    allMcSamples = []

    for index, (inputs,labels) in enumerate(poolLoader):
      MCSamples = []
      inputs = inputs.to(device)
      for _ in range(numMonteCarloSamples):
        outputs = model(inputs)
        softmax = F.softmax(outputs, dim=1)
        MCSamples.append(softmax)


      # MCSamples Dim -> (numMonteCarloSamples, Batch_Size, 10)
      MCSamples = torch.stack(MCSamples)


      if acquisitionFunc == "BALD":
        score = BALD(MCSamples)
      elif acquisitionFunc == "MAX_ENTROPY":
        score = MAX_ENTROPY(MCSamples)
      elif acquisitionFunc == "VARIATION_RATIOS":
        score = VARIATION_RATIOS(MCSamples)
      elif acquisitionFunc == "MSD":
        score = MSD(MCSamples)
      elif acquisitionFunc == "RANDOM":
        score = RANDOM(MCSamples)
      else:
        print(f"Invalid Acquisition Func: {acquisitionFunc}")
        return

      totalScores.append(score)

  totalScores = torch.cat(totalScores)
  vals,indices = torch.topk(totalScores,sorted=True, k =10)
  indices = indices.detach().cpu().tolist()
  indicesUnshuffled = [indicesShuffled[i] for i in indices]

  # Must sort the indices in descending order, this allows us to pop the items
  # from the poolset using the index, ensuring that items with a smaller index
  # won't change position after removing earlier elements

  return sorted(indicesUnshuffled, reverse=True)




#test acquisition functions

def run_tests(acquisitionFunc):
  seeds = [369]
  #seeds = [42,132,999]


  # Repeat the acquisition process 100 times
  # Acquire 10 points each time
  # Repeat each experiment 3 times -> results averaged

  for expNum, seed in enumerate(seeds):
    print(f"Experiment Number: {expNum+1} for Func: {acquisitionFunc}, BAYESIAN")


    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    trainingSet, validationSet, poolSet = get_init_dataSets()


    totalAcquired = len(trainingSet)
    for i in range(100):
      #model is reset each loop
      model = BayesianCNN()
      # Model must always be in training mode so dropout layers remain active
      model = train_model(model, trainingSet)

      accuracy = test_model(model, testSet)

      print(f"Total acquired : {totalAcquired}, Accuracy : {accuracy}, Mode : Bayesian" )


      # Get the indices of the points to move from the poolSet to the trainingSet
      top10Points = getTop10DataPoints(acquisitionFunc, model, poolSet)

      for idx in top10Points:
        item = poolSet.pop(idx)
        trainingSet.append(item)

      totalAcquired += len(top10Points)

    model = BayesianCNN()
    model.train()
    model = train_model(model, trainingSet)
    accuracy = test_model(model, testSet)

    print(f"Total acquired : {totalAcquired}, Accuracy : {accuracy}")

#run_tests("BALD")
#run_tests("MAX_ENTROPY")
#run_tests("VARIATION_RATIOS")
#run_tests("MSD")
#run_tests("RANDOM")

# train_model_deterministic
# test_model_deterministic
# getTop10DataPoints_deterministic
def test_model_deterministic(model, testSet):
  model.eval()
  correctPredictions = 0

  model = model.to(device)

  testLoader = DataLoader(testSet, batch_size=128, shuffle=False)
  with torch.no_grad():

    for inputs,labels in testLoader:

      inputs = inputs.to(device)
      labels = labels.to(device)

      outputs = model(inputs)

      predictedLabels = outputs.argmax(dim=1)

      correctPredictions += (predictedLabels == labels).float().sum().item()

  accuracy = 100 * correctPredictions / len(testSet)
  print(accuracy)
  return accuracy




def getTop10DataPoints_deterministic(acquisitionFunc, model, poolSet):

  # Step 1 -> Score all the points
  # Step 2 -> Return the 10 indices representing the highest scoring points

  batchSize = 128
  indicesShuffled = torch.randperm(len(poolSet)).tolist()

  poolSetShuffled = [poolSet[i] for i in indicesShuffled]
  poolLoader = DataLoader(poolSetShuffled, batchSize, shuffle=False)

  totalScores = []

  model.eval()
  model = model.to(device)

  with torch.no_grad():
    for index, (inputs,labels) in enumerate(poolLoader):
      inputs = inputs.to(device)

      outputs = model(inputs)
      softmax = F.softmax(outputs, dim=1)


      sample = softmax.unsqueeze(0)
      #have to add an additional dimension so it works with the acquisition func

      if acquisitionFunc == "BALD":
        score = BALD(sample)
      elif acquisitionFunc == "MAX_ENTROPY":
        score = MAX_ENTROPY(sample)
      elif acquisitionFunc == "VARIATION_RATIOS":
        score = VARIATION_RATIOS(sample)
      else:
        print(f"Invalid Acquisition Func: {acquisitionFunc}")
        return

      totalScores.append(score)

  totalScores = torch.cat(totalScores)
  vals,indices = torch.topk(totalScores,sorted=True, k =10)
  indices = indices.detach().cpu().tolist()
  indicesUnshuffled = [indicesShuffled[i] for i in indices]

  # Must sort the indices in descending order, this allows us to pop the items
  # from the poolset using the index, ensuring that items with a smaller index
  # won't change position after removing earlier elements

  return sorted(indicesUnshuffled, reverse=True)




def run_tests_deterministic(acquisitionFunc):
  seeds = [369]
  #seeds = [42,132,999]
  # Repeat the acquisition process 100 times
  # Acquire 10 points each time
  # Repeat each experiment 3 times -> results averaged


  for expNum,seed in enumerate(seeds):
    print(f"Experiment Number: {expNum+1} for Func: {acquisitionFunc}, Mode : Deterministic")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




    trainingSet, validationSet, poolSet = get_init_dataSets()


    totalAcquired = len(trainingSet)
    for i in range(100):
      #model is reset each loop
      model = BayesianCNN()
      # Model must always be in training mode so dropout layers remain active
      model = train_model(model, trainingSet)

      accuracy = test_model_deterministic(model, testSet)

      print(f"Total acquired : {totalAcquired}, Accuracy : {accuracy}")


      # Get the indices of the points to move from the poolSet to the trainingSet
      top10Points = getTop10DataPoints_deterministic(acquisitionFunc, model, poolSet)

      for idx in top10Points:
        item = poolSet.pop(idx)
        trainingSet.append(item)

      totalAcquired += len(top10Points)

    model = BayesianCNN()
    model.train()
    model = train_model(model, trainingSet)
    accuracy = test_model_deterministic(model, testSet)

    print(f"Total acquired : {totalAcquired}, Accuracy : {accuracy}")

#run_tests_deterministic("VARIATION_RATIOS")
#run_tests_deterministic("MAX_ENTROPY")
#run_tests_deterministic("BALD")












def BALD_ENERGY(MCSampleLogits, MCSampleSoftmax, threshold, normaliser,alpha=4):
  BALDscore = BALD(MCSampleSoftmax)
  energy = GET_ENERGY(MCSampleLogits)

  # We only want to consider points that are in distripution.
  # The threshold will act as a neutraliser
  # if the energy score is in the wrong direction it will hugely penalise the point.
  # if it is in distribution, we do not want to hugely improve a point
  # as it should be conidered equal

  gate = torch.sigmoid((energy-threshold)/normaliser)
  return BALDscore*(gate**alpha)



def GET_ENERGY(MCSampleLogits, temp = 20):
  averageLogits = MCSampleLogits.mean(dim = 0)

  return -temp*torch.logsumexp(averageLogits/ temp, dim =1)



def get_threshold(model,validationSet,percentile = 95,numMonteCarloSamples = 100):
  model.train()
  model = model.to(device)

  validationLoader = DataLoader(validationSet, batch_size=128, shuffle=False)
  allEnergy = []

  with torch.no_grad():
    allMcSamples = []
    for index, (inputs,labels) in enumerate(validationLoader):
      MCSampleLogits = []
      inputs = inputs.to(device)
      for _ in range(numMonteCarloSamples):
        outputs = model(inputs)
        MCSampleLogits.append(outputs)
      MCSampleLogits = torch.stack(MCSampleLogits)
      energy = GET_ENERGY(MCSampleLogits)
      allEnergy.append(energy.detach().cpu())

  allEnergy = torch.cat(allEnergy)
  threshold = torch.quantile(allEnergy, percentile/100).item()
  normaliser = allEnergy.std(unbiased=False).item()+1e-8

  return threshold,normaliser






def getTop10DataPointsOOD(acquisitionFunc, model, poolSet, validationSet):

  # Step 1 -> Score all the points
  # Step 2 -> Return the 10 indices representing the highest scoring points

  numMonteCarloSamples = 100
  batchSize = 128


  indicesShuffled = torch.randperm(len(poolSet)).tolist()

  poolSetShuffled = [poolSet[i] for i in indicesShuffled]
  poolLoader = DataLoader(poolSetShuffled, batchSize, shuffle=False)

  totalScores = []

  threshold,normaliser = get_threshold(model,validationSet)

  model.train()
  model = model.to(device)

  with torch.no_grad():
    allMcSamples = []

    for index, (inputs,labels) in enumerate(poolLoader):
      MCSampleLogits = []
      MCSampleSoftmax = []
      inputs = inputs.to(device)
      for _ in range(numMonteCarloSamples):
        outputs = model(inputs)
        MCSampleLogits.append(outputs)
        softmax = F.softmax(outputs, dim=1)
        MCSampleSoftmax.append(softmax)

      MCSampleLogits = torch.stack(MCSampleLogits)
      MCSampleSoftmax = torch.stack(MCSampleSoftmax)

      if acquisitionFunc == "BALD_ENERGY":
        score = BALD_ENERGY(MCSampleLogits,MCSampleSoftmax,threshold,normaliser)

      else:
        print(f"Invalid Acquisition Func: {acquisitionFunc}")
        return

      totalScores.append(score)

  totalScores = torch.cat(totalScores)
  vals,indices = torch.topk(totalScores,sorted=True, k =10)
  indices = indices.detach().cpu().tolist()
  indicesUnshuffled = [indicesShuffled[i] for i in indices]

  # Must sort the indices in descending order, this allows us to pop the items
  # from the poolset using the index, ensuring that items with a smaller index
  # won't change position after removing earlier elements

  return sorted(indicesUnshuffled, reverse=True)




#test acquisition functions

fashionSet = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)


def contaminate_data(percentage, poolSet):
  poolSetLen = len(poolSet)
  amountToChange = int(poolSetLen*percentage)

  indicesShuffled = torch.randperm(len(poolSet)).tolist()

  indicesShuffled = indicesShuffled[:amountToChange]


  fashionIndices = torch.randperm(len(fashionSet)).tolist()
  fashionIndices = fashionIndices[:amountToChange]


  for i,idx in enumerate(indicesShuffled):
    input,output = fashionSet[fashionIndices[i]]

    #label set to -1 to show that it is ood
    poolSet[idx] = (input,-1)

  return poolSet


def run_tests_OOD(acquisitionFunc,poisonPercentage,discardPolicy,seeds):





  # Repeat the acquisition process 100 times
  # Acquire 10 points each time
  # Repeat each experiment 3 times -> results averaged

  for expNum, seed in enumerate(seeds):
    print(f"Experiment Number: {expNum+1} for Func: {acquisitionFunc}, BAYESIAN")


    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    trainingSet, validationSet, poolSet = get_init_dataSets()

    if poisonPercentage > 0:
      poolSet = contaminate_data(poisonPercentage,poolSet)



    totalAcquired = len(trainingSet)

    totalAttempts = 0
    totalOODAttemps = 0

    for i in range(70):
      #model is reset each loop
      model = BayesianCNN()
      # Model must always be in training mode so dropout layers remain active
      model = train_model(model, trainingSet)

      accuracy = test_model(model, testSet)

      print(f"Total acquired : {totalAcquired}, Accuracy : {accuracy}, Mode : Bayesian" )



      if acquisitionFunc == "BALD_ENERGY":
        top10Points = getTop10DataPointsOOD(acquisitionFunc, model, poolSet, validationSet)


      else:
        # Get the indices of the points to move from the poolSet to the trainingSet
        top10Points = getTop10DataPoints(acquisitionFunc, model, poolSet)

      for idx in top10Points:
        item = poolSet.pop(idx)

        totalAttempts += 1
        if item[1] == -1:
          totalOODAttemps += 1
          if discardPolicy == "keep":
            x,y = item
            newItem = (x,int(np.random.randint(0,10)))
            trainingSet.append(newItem)
            totalAcquired += 1
        else:
          trainingSet.append(item)
          totalAcquired += 1




      print(f"Attempts: {totalAttempts}, OOD: {totalOODAttemps} ({totalOODAttemps/max(1,totalAttempts):.2%})")

    model = BayesianCNN()
    model.train()
    model = train_model(model, trainingSet)
    accuracy = test_model(model, testSet)

    print(f"Total acquired : {totalAcquired}, Accuracy : {accuracy}")

#run_tests("BALD")
#run_tests("MAX_ENTROPY")
#run_tests("VARIATION_RATIOS")
#run_tests("MSD")




seeds = [42,132,999]

for s in seeds:

  for p in [0.1, 0.5]:
      for f in ["BALD", "BALD_ENERGY", "RANDOM", "MSD", "VARIATION_RATIOS", "MAX_ENTROPY"]:
          print(f"seed={s}, mode=discard, p={p}, func={f}")
          run_tests_OOD(f, p, "discard",[s])

  for f in ["BALD", "BALD_ENERGY"]:
      print(f"seed={s}, mode=keep, p=0.3, func={f}")
      run_tests_OOD(f, 0.3, "keep",[s])











