from ultralytics import YOLO
if __name__ == '__main__':
	# Load a model
	model = YOLO("yolov8m.pt")

	# Train the model
	train_results = model.train(
    	data="F:\Code\Computer_Science_Project\yolov8\data.yaml",  # path to dataset YAML
    	epochs=100,  # number of training epochs
    	imgsz=640,  # training image size
    	device=0, 
	)