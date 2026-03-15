import cv2
import torch
import pathlib
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from collections import defaultdict
from ultralytics.utils.plotting import Annotator
import cvzone
pathlib.PosixPath = pathlib.WindowsPath
model = YOLO("bestyolov8.pt")
object_tracker = {}
counted_ids = set()
person_state = {}
from deep_sort_realtime.deepsort_tracker import DeepSort
from random import randint
import time
deepsort = DeepSort(
                    max_age=10,
                    n_init=1,
                    max_iou_distance=0.6,
                    nms_max_overlap=0.6,
                    max_cosine_distance=0.6,
                    gating_only_position=True,
                    override_track_class=None,
                    half=True,
                    bgr=True,
                    nn_budget=50,
                    embedder_gpu=True,
                    )
class MyPerson:
    tracks = []
    def __init__(self, i, xi, yi , wi , hi , max_age):
        self.i = i
        self.x = xi
        self.y = yi
        self.tracks = []
        self.R = randint(0,255)
        self.G = randint(0,255)
        self.B = randint(0,255)
        self.done = False
        self.state = '0'
        self.state_walk = '0'
        self.moving_state = ''
        self.going = ''
        self.state_going = False
        self.age = 0
        self.max_age = max_age
        self.dir = None
        # add
        self.h = hi
        self.w = wi
    def getRGB(self):
        return (self.R,self.G,self.B)
    def getTracks(self):
        return self.tracks
    def getId(self):
        return self.i
    def getState(self):
        return self.state
    def getDir(self):
        return self.dir
    def getX(self):
        return self.x
    def getY(self):
        return self.y
    def getH(self):
        return self.h
    def getW(self):
        return self.w
    def getDone(self):
        return self.done
    def getMstate(self):
        return self.moving_state
    def getGstate(self):
        return self.state_going
    def getGoing(self):
        return self.going
    def set_GoingUp(self):
        self.going = "up"
    def set_GoingDown(self):
        self.going = "down"
    def setState(self):
        self.state_going = True
    def updateCoords(self, xn, yn , wn , hn):
        self.age = 0
        self.tracks.append([self.x,self.y])
        self.x = xn
        self.y = yn
        self.h = hn
        self.w = wn
        if len(self.tracks) >= 2:
            if self.tracks[-1][1] < self.tracks[-2][1]:  # ถ้า y ลดลง แสดงว่าเดินขึ้น
                self.moving_state = "up"
            elif self.tracks[-1][1] > self.tracks[-2][1]:  # ถ้า y เพิ่มขึ้น แสดงว่าเดินลง
                self.moving_state = "down"
    def setDone(self):
        self.done = True
    def timedOut(self):
        return self.done
    def going_UP(self,mid_start,mid_end):
        if len(self.tracks) >= 2:
            if self.state == '0':
                if self.tracks[-1][1] < mid_end and self.tracks[-2][1] >= mid_end and self.going =="up": #cruzo la linea
                    state = '1'
                    self.dir = 'up'
                    return True
            else:
                return False
        else:
            return False
    def going_DOWN(self,mid_start,mid_end):
        if len(self.tracks) >= 2:
            if self.state == '0':
                if self.tracks[-1][1] > mid_start and self.tracks[-2][1] <= mid_start and self.going=="down": #cruzo la linea
                    state = '1'
                    self.dir = 'down'
                    return True
            else:
                return False
        else:
            return False
    def age_one(self):
        self.age += 1
        if self.age > self.max_age:
            self.done = True
        return True
    def reversed_direction(self, mid_start, mid_end):
        if len(self.tracks) >= 2:
            if self.dir == 'up' and self.tracks[-1][1] > mid_start and self.tracks[-2][1] <= mid_start:
                self.dir = 'down'
                return 'down'
            elif self.dir == 'down' and self.tracks[-1][1] < mid_end and self.tracks[-2][1] >= mid_end:
                self.dir = 'up'
                return 'up'
        return None
class MultiPerson:
    def __init__(self, persons, xi, yi):
        self.persons = persons
        self.x = xi
        self.y = yi
        self.tracks = []
        self.R = randint(0,255)
        self.G = randint(0,255)
        self.B = randint(0,255)
        self.done = False
def get_center_line(frame):
    h, _, _ = frame.shape
    return h // 2
def draw_label(frame, label, x, y, color=(0, 255, 0)):
    font_scale = 0.5
    thickness = 1
    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
def calculate_iou(box1,box2):
    x1,y1,x2,y2 = box1
    x1p,y1p,x2p,y2p = box2
    xi1 , yi1 = max(x1,x1p) , max(y1,y1p)
    xi2 , yi2 = min(x2,x2p) , min(y2,y2p)
    inter_area = max(0, xi2 - xi1) * max(0 , yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2p - x1p) * (y2p - y1p)
    union_area = box1_area + box2_area - inter_area
    if union_area == 0:
        return 0
    return inter_area / union_area
# Kalman Filter
def linear_assignment(cost_matrix):
    try:
        import lap #linear assignment problem solver
        _, x, y = lap.lapjv(cost_matrix, extend_cost = True)
        return np.array([[y[i],i] for i in x if i>=0])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x,y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x,y)))


"""From SORT: Computes IOU between two boxes in the form [x1,y1,x2,y2]"""
def iou_batch(bb_test, bb_gt):
    
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    
    xx1 = np.maximum(bb_test[...,0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o = wh / ((bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])                                      
    + (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1]) - wh)
    return(o)


"""Takes a bounding box in the form [x1,y1,x2,y2] and returns z in the form [x,y,s,r] where x,y is the center of the box and s is the scale/area and r is the aspect ratio"""
def convert_bbox_to_z(bbox):
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w/2.
    y = bbox[1] + h/2.
    s = w * h    
    #scale is just area
    r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))


"""Takes a bounding box in the centre form [x,y,s,r] and returns it in the form
    [x1,y1,x2,y2] where x1,y1 is the top left and x2,y2 is the bottom right"""
def convert_x_to_bbox(x, score=None):
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if(score==None):
        return np.array([x[0]-w/2.,x[1]-h/2.,x[0]+w/2.,x[1]+h/2.]).reshape((1,4))
    else:
        return np.array([x[0]-w/2.,x[1]-h/2.,x[0]+w/2.,x[1]+h/2.,score]).reshape((1,5))

"""This class represents the internal state of individual tracked objects observed as bbox."""
class KalmanBoxTracker(object):
    
    count = 0
    def __init__(self, bbox):
        """
        Initialize a tracker using initial bounding box
        
        Parameter 'bbox' must have 'detected class' int number at the -1 position.
        """
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1,0,0,0,1,0,0],[0,1,0,0,0,1,0],[0,0,1,0,0,0,1],[0,0,0,1,0,0,0],[0,0,0,0,1,0,0],[0,0,0,0,0,1,0],[0,0,0,0,0,0,1]])
        self.kf.H = np.array([[1,0,0,0,0,0,0],[0,1,0,0,0,0,0],[0,0,1,0,0,0,0],[0,0,0,1,0,0,0]])

        self.kf.R[2:,2:] *= 10. # R: Covariance matrix of measurement noise (set to high for noisy inputs -> more 'inertia' of boxes')
        self.kf.P[4:,4:] *= 1000. #give high uncertainty to the unobservable initial velocities
        self.kf.P *= 10.
        self.kf.Q[-1,-1] *= 0.5 # Q: Covariance matrix of process noise (set to high for erratically moving things)
        self.kf.Q[4:,4:] *= 0.5

        self.kf.x[:4] = convert_bbox_to_z(bbox) # STATE VECTOR
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.centroidarr = []
        CX = (bbox[0]+bbox[2])//2
        CY = (bbox[1]+bbox[3])//2
        self.centroidarr.append((CX,CY))
        
        
        #keep yolov5 detected class information
        self.detclass = bbox[5]
        
    def update(self, bbox):
        """
        Updates the state vector with observed bbox
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))
        self.detclass = bbox[5]
        CX = (bbox[0]+bbox[2])//2
        CY = (bbox[1]+bbox[3])//2
        self.centroidarr.append((CX,CY))
        
    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate
        """
        if((self.kf.x[6]+self.kf.x[2])<=0):
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if(self.time_since_update>0):
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        # bbox=self.history[-1]
        # CX = (bbox[0]+bbox[2])/2
        # CY = (bbox[1]+bbox[3])/2
        # self.centroidarr.append((CX,CY))
        
        return self.history[-1]
    
    
    def get_state(self):
        """
        Returns the current bounding box estimate
        # test
        arr1 = np.array([[1,2,3,4]])
        arr2 = np.array([0])
        arr3 = np.expand_dims(arr2, 0)
        np.concatenate((arr1,arr3), axis=1)
        """
        arr_detclass = np.expand_dims(np.array([self.detclass]), 0)
        
        arr_u_dot = np.expand_dims(self.kf.x[4],0)
        arr_v_dot = np.expand_dims(self.kf.x[5],0)
        arr_s_dot = np.expand_dims(self.kf.x[6],0)
        
        return np.concatenate((convert_x_to_bbox(self.kf.x), arr_detclass, arr_u_dot, arr_v_dot, arr_s_dot), axis=1)
    
def associate_detections_to_trackers(detections, trackers, iou_threshold = 0.3):
    """
    Assigns detections to tracked object (both represented as bounding boxes)
    Returns 3 lists of 
    1. matches,
    2. unmatched_detections
    3. unmatched_trackers
    """
    if(len(trackers)==0):
        return np.empty((0,2),dtype=int), np.arange(len(detections)), np.empty((0,5),dtype=int)
    
    iou_matrix = iou_batch(detections, trackers)
    
    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() ==1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-iou_matrix)
    else:
        matched_indices = np.empty(shape=(0,2))
    
    unmatched_detections = []
    for d, det in enumerate(detections):
        if(d not in matched_indices[:,0]):
            unmatched_detections.append(d)
    
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if(t not in matched_indices[:,1]):
            unmatched_trackers.append(t)
    
    #filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if(iou_matrix[m[0], m[1]]<iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1,2))
    
    if(len(matches)==0):
        matches = np.empty((0,2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)
        
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)
    

class Sort(object):
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        """
        Parameters for SORT
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
    def getTrackers(self,):
        return self.trackers
        
    def update(self, dets= np.empty((0,6))):
        """
        Parameters:
        'dets' - a numpy array of detection in the format [[x1, y1, x2, y2, score], [x1,y1,x2,y2,score],...]
        
        Ensure to call this method even frame has no detections. (pass np.empty((0,5)))
        
        Returns a similar array, where the last column is object ID (replacing confidence score)
        
        NOTE: The number of objects returned may differ from the number of objects provided.
        """
        self.frame_count += 1
        
        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 6))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0, 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(dets, trks, self.iou_threshold)
        
        # Update matched trackers with assigned detections
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])
            
        # Create and initialize new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(np.hstack((dets[i,:], np.array([0]))))
            #trk = KalmanBoxTracker(np.hstack(dets[i,:])
            self.trackers.append(trk)
        
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id+1])).reshape(1,-1)) #+1'd because MOT benchmark requires positive value
            i -= 1
            #remove dead tracklet
            if(trk.time_since_update >self.max_age):
                self.trackers.pop(i)
        if(len(ret) > 0):
            return np.concatenate(ret)
        return np.empty((0,6))

count_in = 0
count_out = 0

# input_video_path = 'copy_7F897CDD-D22E-41E2-B919-453C65409AF5.mov'  # ใส่ path ของวิดีโอที่ต้องการตรวจจับ
input_video_path = 'TEST_VIEW_2.mp4'  # ใส่ path ของวิดีโอที่ต้องการตรวจจับ
#output_video_path = 'head_count_1_1_DeepSort.mp4'  # ชื่อไฟล์วิดีโอผลลัพธ์
output_video_path = 'test_view2_1_yolov8vTrack.mp4'
cap = cv2.VideoCapture(input_video_path)

# ตรวจสอบว่ากำลังโหลดวิดีโอสำเร็จ
if not cap.isOpened():
    print("ไม่สามารถเปิดวิดีโอได้")
    exit()

# กำหนดการตั้งค่าของวิดีโอเอาต์พุต
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # ใช้โค้ดสำหรับเขียนไฟล์ MP4
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
frameArea = height*width
areaTH = frameArea/250
line_up = int((2*(height/5)) - 200)
line_down = int((3*(height/5)) + 200)
# up_limit = int(1*(frame_height/5))
up_limit = int((height/2))
# down_limit = int(4*(frame_height/5))
down_limit = int((height/2))
line_down_color = (255,0,0)
line_up_color = (0,0,255)
pt1 = [0,line_down]
pt2 = [width,line_down]
pts_L1 = np.array([pt1,pt2], np.int32)
pts_L1 = pts_L1.reshape((-1,1,2))
pt3 = [0,line_up]
pt4 = [width,line_up]
pts_L2 = np.array([pt3,pt4],np.int32)
pts_L2 = pts_L2.reshape((-1,1,2))
pt5 =  [0, up_limit];
pt6 =  [width, up_limit];
pts_L3 = np.array([pt5,pt6], np.int32)
pts_L3 = pts_L3.reshape((-1,1,2))
pt7 =  [0, down_limit];
pt8 =  [width, down_limit];
pts_L4 = np.array([pt7,pt8], np.int32)
pts_L4 = pts_L4.reshape((-1,1,2))
font = cv2.FONT_HERSHEY_SIMPLEX
persons = []
max_p_age = 5
pid =1
already_counted = set()
detections = []
multi_person = MultiPerson(persons,0,0)
track_history = defaultdict(lambda:[])
area1=[(0,(height//2)+200),(0,(height //2)+300),(width,(height//2)+300),(width,(height//2)+200)]
area2=[(0,(height//2)+350),(0,height - 50),(width,height - 50),(width,(height//2)+350)]
er = {}
counter1 = []
ex = {}
counter2 = []
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # center_line = get_center_line(frame)
    # cv2.line(frame, (0, center_line), (frame.shape[1], center_line), (0, 255, 255), 2)

    results = model.track(frame,conf=0.3,iou=0.45,persist=True,verbose=False) 
    boxes = results[0].boxes.xyxy.tolist()
    classes = results[0].boxes.cls.tolist()
    names = results[0].names
    confidences = results[0].boxes.conf.tolist()
    annotated_frame = results[0].plot()

    if results[0].boxes.id is not None:
        track_ids = results[0].boxes.id.tolist()
    else:
        track_ids = [-1] * len(boxes)
    for bbox , track_id , cls in zip(boxes,track_ids , classes):
        x1 , y1 , x2 , y2 = map(int, bbox)
        state = ""
        going = ""
        track = track_history[track_id]
        track.append((float(x1),float(y1)))
        if len(track) > 5:
            track.pop(0)

        if track_id == -1:
            continue
        new = True
        for p in multi_person.persons:
            if p.getId() == track_id:
                state = p.getDir()
                going = p.getGoing()
                if abs(int(x1)) <= width and abs(int(y1)) <= height:
                    new = False
                    p.updateCoords(int(x1),int(y1),int(x2),int(y2))
                    label = f"ID: {track_id} :{state} , {going}"
                    labelSize , baseLine = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.7,2)
                    label_ymin = max(int(bbox[1]),labelSize[1] +10)
                    cv2.rectangle(frame , (int(bbox[0]),label_ymin - labelSize[1] - 10) , (int(bbox[0]) + labelSize[0] , label_ymin + baseLine -10) , (255,255,255) , cv2.FILLED)
                    text_position = (int(bbox[0]), label_ymin - 7)  # Position above the box
                    cv2.putText(frame, label, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                    if p.getGstate() == False:
                        p.setState()
                        temp = p.getTracks()
                        if temp[0][1] <= down_limit:
                            p.set_GoingDown()
                        elif temp[0][1] >= up_limit:
                            p.set_GoingUp()
                    if track_id not in already_counted:
                        if p.going_UP(line_down,line_up):
                            already_counted.add(track_id)
                            count_out+=1
                            print(f"ID: {track_id} crossed going up at {time.strftime('%c')} : count out [{count_out}]")
                        elif p.going_DOWN(line_down,line_up):
                            already_counted.add(track_id)
                            count_in+=1
                            print(f"ID: {track_id} crossed going down at {time.strftime('%c')} : count in [{count_in}]")
                    reversed_dir = p.reversed_direction(line_down, line_up)
                    if reversed_dir == 'up' and track_id in already_counted:
                        count_out += 1
                        print(f"ID: {track_id} reversed direction to down at {time.strftime('%c')} : count out [{count_in}] s:{state}")
                    elif reversed_dir == 'down' and track_id in already_counted:
                        count_in += 1
                        print(f"ID: {track_id} reversed direction to up at {time.strftime('%c')} : count in [{count_out}] s:{state}")
                    if p.getDir() == 'down' and p.getY() > down_limit:
                        p.setDone()
                    elif p.getDir() == 'up' and p.getY() < up_limit:
                        p.setDone()
                    
        if new:
            new_tracker = MyPerson(track_id,int(x1),int(y1),int(x2),int(y2),max_p_age)
            multi_person.persons.append(new_tracker)
        
    # this like draw tracker on frame
    # Draw bounding box
        color = (0, 255, 0)  # Green color for bounding box
        cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)

    cv2.polylines(frame, [pts_L1], False, line_down_color, 2)
    cv2.polylines(frame, [pts_L2], False, line_up_color, 2)
    cv2.polylines(frame, [pts_L3], False, (0,0,0), 2)
    cv2.polylines(frame, [pts_L4], False, (0,0,0), 2)
    cv2.putText(frame, f'Walk-in: {count_in}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'Walk-out: {count_out}', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f'Diff : {abs(count_in - count_out)}', (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0,0), 2)

    # บันทึกเฟรมในวิดีโอผลลัพธ์
    out.write(frame)



cap.release()
out.release()
