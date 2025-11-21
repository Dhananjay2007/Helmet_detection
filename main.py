from torch._dynamo.config import verbose
from ultralytics import YOLO
def main():
        # Initialize the YOLO model with the weights
    model = YOLO("C:/PycharmProjects/yolov8l.pt")

        # Train the model
    results = model.train(data="C:/PycharmProjects/dataset/data.yaml", epochs=50, optimizer='auto',pretrained='C:/PycharmProjects/pythonProject1/runs/detect/train12/weights/last.pt',verbose=True,batch=16,save=True,seed=0,val=True)

    # Assuming 'model' is your trained model instance
    model.save('best.pt')

if __name__ == '__main__':
    main()
p