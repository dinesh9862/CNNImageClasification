import torch

def evaluate_model(
    model,
    data_loader,
    device
):
    model.eval()

    correct = 0
    total = 0

    total_loss = 0.0

    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total

    average_loss = total_loss / len(data_loader)

    return average_loss, accuracy