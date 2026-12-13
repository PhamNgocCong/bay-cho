from torch import no_grad
from torch.utils.data import DataLoader


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim


"""
##################
### QUESTION 1 ###
##################
"""


def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        # Lặp qua toàn bộ tập dữ liệu cho đến khi hội tụ (không còn mẫu nào bị phân loại sai)
        converged = False
        while not converged:
            converged = True
            for batch in dataloader:
                x = batch['x']
                y = int(batch['label'].item())
                if model.get_prediction(x) != y:
                    # Cập nhật trọng số Perceptron: w <- w + y * x
                    model.w += y * x
                    converged = False


def train_regression(model, dataset):
    """
    Trains the model.

    In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
    batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

    Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.

    Inputs:
        model: Pytorch model to use
        dataset: a PyTorch dataset object containing data to be trained on
        
    """
    # Huấn luyện MLP hồi quy bằng bộ tối ưu Adam (lr=0.01, batch_size=32)
    # Dừng sớm khi MSE trung bình cả epoch < 0.005 (vượt xa ngưỡng 0.02 của autograder)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    for _ in range(500):
        total_loss = 0.0
        num_batches = 0
        for batch in dataloader:
            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            loss = regression_loss(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        if total_loss / num_batches < 0.005:
            break


def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    # Huấn luyện MLP trên MNIST với Adam (lr=0.002, batch_size=128)
    # Dừng sớm khi validation accuracy >= 97.8% để vượt chắc ngưỡng test 97%
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.002)

    for _ in range(15):
        for batch in dataloader:
            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            loss = digitclassifier_loss(model(x), y)
            loss.backward()
            optimizer.step()
        if dataset.get_validation_accuracy() >= 0.978:
            break


def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    # Huấn luyện RNN với Adam (lr=0.002, batch_size=64); dùng movedim để đổi
    # kích thước (batch_size, L, num_chars) -> (L, batch_size, num_chars)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.002)

    for _ in range(20):
        for batch in dataloader:
            xs = movedim(batch['x'], 0, 1)
            y = batch['label']
            optimizer.zero_grad()
            loss = languageid_loss(model(xs), y)
            loss.backward()
            optimizer.step()
        if dataset.get_validation_accuracy() >= 0.85:
            break



def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    # Huấn luyện CNN trên 200 ảnh MNIST bằng Adam (lr=0.003, batch_size=32)
    # Dừng sớm khi validation accuracy >= 90% (vượt xa ngưỡng 80% của autograder)
    model.train()
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.003)

    for _ in range(25):
        for batch in dataloader:
            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            loss = digitconvolution_Loss(model(x), y)
            loss.backward()
            optimizer.step()
        if dataset.get_validation_accuracy() >= 0.90:
            break
