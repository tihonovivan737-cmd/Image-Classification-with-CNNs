import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

batch_size = 100
num_classes = 10
learning_rate = 0.1
num_epochs = 15

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(device)

train_dataset = torchvision.datasets.CIFAR10(root='./data',
                                             train=True,
                                             download=True,
                                             transform=transforms.Compose([transforms.ToTensor(),
                                                                           transforms.Normalize((0.5, 0.5, 0.5),
                                                                                                (0.5, 0.5, 0.5))]))

test_dataset = torchvision.datasets.CIFAR10(root='./data',
                                            train=False,
                                            download=True,
                                            transform=transforms.Compose([transforms.ToTensor(),
                                                                          transforms.Normalize((0.5, 0.5, 0.5),
                                                                                               (0.5, 0.5, 0.5))]))

train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=batch_size,
                                           shuffle=True)

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                          batch_size=batch_size,
                                          shuffle=False)

classes = ('Airplane', 'Car', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse', 'Ship', 'Truck')


class AlexNet(nn.Module):
    def __init__(self, classes):
        super(AlexNet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.Sigmoid(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.Sigmoid(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.Sigmoid(),
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.Sigmoid(),
        )

        self.layer5 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.Sigmoid(),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(256 * 3 * 3, 1024),
            nn.Sigmoid())
        self.fc2 = nn.Sequential(
            nn.Linear(1024, 512),
            nn.Sigmoid())

        self.fc3 = nn.Sequential(
            nn.Linear(512, classes))

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, num_classes):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Sequential(
            nn.Linear(512, 256),
            nn.Sigmoid())
        self.fc2 = nn.Sequential(
            nn.Linear(256, 256),
            nn.Sigmoid())

        self.fc3 = nn.Sequential(
            nn.Linear(256, num_classes))

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.fc2(out)
        out = self.fc3(out)
        return out


def initialize_model_and_optimizer(model_choice, optimizer_choice, learning_rate):
    if model_choice == '1':
        model = AlexNet(num_classes).to(device)
        model_name = "AlexNet"
    elif model_choice == '2':
        model = ResNet(num_classes).to(device)
        model_name = "ResNet"
    else:
        raise ValueError("Неверный выбор модели")

    if optimizer_choice == '1':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
        optimizer_name = "SGD"
    elif optimizer_choice == '2':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        optimizer_name = "Adam"
    else:
        raise ValueError("Неверный выбор оптимизатора")

    filename = f"{model_name}+{optimizer_name}.txt"
    return model, optimizer, filename


print("Выберите модель:")
print("1: AlexNet")
print("2: ResNet")
model_choice = input("Введите 1 или 2 для выбора модели: ")

print("Выберите оптимизатор:")
print("1: SGD")
print("2: Adam")
optimizer_choice = input("Введите 1 или 2 для выбора оптимизатора: ")

model, optimizer, filename = initialize_model_and_optimizer(model_choice, optimizer_choice, learning_rate)


def train_and_test_model(model, optimizer, filename):
    criterion = nn.CrossEntropyLoss()
    with open(filename, 'w') as f:

        for epoch in range(num_epochs):
            model.train()
            for i, (images, labels) in enumerate(train_loader):
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss_train = criterion(outputs, labels)

                optimizer.zero_grad()
                loss_train.backward()
                optimizer.step()

                if (i + 1) % 100 == 0:
                    print(
                        f'(Train) Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss_train.item():.4f}')
                    f.write(
                        f'(Train) Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss_train.item():.4f}\n')

            for i, (images, labels) in enumerate(test_loader):
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss_test = criterion(outputs, labels)

                if (i + 1) % 100 == 0:
                    print(
                        f'\n(Test) Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(test_loader)}], Loss: {loss_test.item():.4f}')
                    f.write(
                        f'\n(Test) Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(test_loader)}], Loss: {loss_test.item():.4f}\n')

            model.eval()
            with torch.no_grad():
                correct = 0
                total = 0
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            accuracy_train = 100 * correct / total
            f.write(f'\n(Train) Accuracy: {accuracy_train:.2f}%')
            print(f'\n(Train) Точность модели на тренировочных изображениях: {accuracy_train:.2f}%')

            with torch.no_grad():
                correct = 0
                total = 0
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            accuracy_test = 100 * correct / total
            f.write(f'\n(Test) Accuracy: {accuracy_test:.2f}%\n')
            print(f'(Test) Точность модели на тестовых изображениях: {accuracy_test:.2f}%\n')


train_and_test_model(model, optimizer, filename)
