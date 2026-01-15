# libraries
import cv2
import numpy as np
import pandas as pd
import os
from PIL import Image
import matplotlib.pyplot as plt
import glob
from scipy.spatial import distance
from tools import * 
from pytorchyolo import detect, models 

#To Do: 
# in vis_pic: enumerate detections and draw the number in the image for better distinquishinig them. 
# maybe showing different classes in different colors. 

#needs numpy, opencv, cv2 and os
def vis_picture(filename="R3_P35_22_90",
                image_path="data/custom_rot/images", 
                label_path="data/custom_rot/labels",
                pred_label_path=None,
                output_path=None, #"output",
                show=True,
                bounding_box=True,
                ac_d=None,
                enumerate_predictions=True,
                zoom=1.0
):
   #catch input errors
    if filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.txt'): #check if the filename got also its ending. 
        filename= filename[:-len('.jpg')]
    is_numeric_filename = filename.isdigit()

    if pred_label_path is not None:
        pred_label_file = f"{pred_label_path}/{filename}.txt"
        if not os.path.exists(pred_label_file):
            print(f"Warning: Predicted label file not found for {filename} in {pred_label_path}. Continuing as if no predicted labels were given.")
            pred_label_path = None

   #setting parameters 
    image=f"{image_path}/{filename}.jpg"
    label=f"{label_path}/{filename}.txt"

   # check the given paths contain the right files
    if not os.path.exists(image):
        raise FileNotFoundError(f"img file not found: {image}")
    if not os.path.exists(label):
        raise FileNotFoundError(f"label file not found: {label}")
    
    if output_path is not None: 
        if not output_path.startswith("/") and not None: 
            output_path = f"./{output_path}"

        if bounding_box:
            output=f"{output_path}/{filename}_with_bounding_boxes.jpg" 
        else: 
            output=f"{output_path}/{filename}.jpg" 

        if not os.path.exists(output_path):
            os.makedirs(output_path)
            print(f"created the output reposistory: {output_path}")   

    if pred_label_path is not None:
        pred_label=f"{pred_label_path}/{filename}.txt"
    else: 
        enumerate_predictions=False
    
   # load the picture 
    image = cv2.imread(image) 
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    scaley, scalex = np.shape(image)[:2]

    # Apply zoom if requested
    offset_x, offset_y, zoom_factor = 0, 0, 1.0
    if zoom > 1.0:
        image, offset_x, offset_y, zoom_factor = apply_center_zoom(image, zoom)
    
   # load the labels
    with open(label, "r") as file:
        content = file.readlines()
    
   # transmit the coordinates out of the label files. 
    x, y, w, h, classes = [], [], [], [], []
    for line in content:
        sep = line.split(' ') #seperator
        if len(sep) >= 5:
            try:
                classes.append(int(sep[0]))
                x.append(float(sep[1]))
                y.append(float(sep[2]))
                w.append(float(sep[3]))
                h.append(float(sep[4]))

            except ValueError:
                print(f"Error in file {label}: {sep}")  # Identify which file has bad data
                continue  # Skip bad line
            
        else: 
            print(f"the label file {label_path} consists of less than 5 values, check the content of these file.")
            raise ValueError(f"The {filename} should contain at least 5 values per line.") 

    # Transform coordinates if zoomed
    if zoom > 1.0:
        x, y = transform_coordinates(x, y, offset_x, offset_y, zoom_factor, scalex, scaley)
        w = np.array(w) * zoom_factor # Scale bounding box dimensions
        h = np.array(h) * zoom_factor

    # Define colors for different classes
    class_colors = {
    0: (255, 0, 0),        # Bright Red - regular filopodia
    1: (255, 100, 0),      # Darker Orange - baby filopodia
    }

   # drawing of the bounding boxes
    if bounding_box:
        for i in range(len(x)):
            color = class_colors.get(classes[i], (0, 255, 0))
            x0 = (x[i] - w[i] / 2) * scalex
            x1 = (x[i] + w[i] / 2) * scalex
            y0 = (y[i] - h[i] / 2) * scaley
            y1 = (y[i] + h[i] / 2) * scaley

            start_point = (int(x0), int(y0))
            end_point = (int(x1), int(y1))
            cv2.rectangle(image, start_point, end_point, color=color, thickness=2)
    
   # drawing of the midpoints of the bounding boxes
    mid_points = np.c_[(np.array(x) * scalex), (np.array(y) * scaley)]

    enumerate_manual = (not bounding_box and show and ac_d is None and enumerate_predictions is False)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_color = (255, 255, 255) # white text-color
    font_thickness = 1
    
    for i, mitte in enumerate(mid_points): 
        color = class_colors.get(classes[i], (0, 255, 0))
        cv2.circle(image, (int(mitte[0]), int(mitte[1])), 1 if is_numeric_filename else  2, color=color, thickness=1 if is_numeric_filename else  2)

        # Add enumeration for manual points if conditions are met
        if enumerate_manual:
            text = str(i)
            text_position = (int(mitte[0]) + 5, int(mitte[1]) - 5)  # Offset text position slightly
            cv2.putText(image, text, text_position, font, font_scale, font_color, font_thickness)

        # for finding the best accepted distance in mid_points: 
        if ac_d is not None and bounding_box is False:
            cv2.circle(image, (int(mitte[0]), int(mitte[1])), radius=ac_d, color=color, thickness=1)


   # drawing of the predicted points. 
    if pred_label_path is not None:
        with open(pred_label, "r") as file:
            content = file.readlines()
        x2, y2, w2, h2, pred_classes = [], [], [], [], []
        for line in content:
            sep = line.split(' ')
            if len(sep) >= 5:
                pred_classes.append(int(sep[0]))
                x2.append(float(sep[1]))
                y2.append(float(sep[2]))
                w2.append(float(sep[3]))
                h2.append(float(sep[4]))
            else: 
                print(f"the label file {pred_label_path} consists of less than 5 values, check the content of these file.")
        
        # Transform predicted coordinates if zoomed
        if zoom > 1.0:
            x2, y2 = transform_coordinates(x2, y2, offset_x, offset_y, zoom_factor, scalex, scaley)
            w2 = np.array(w2) * zoom_factor
            h2 = np.array(h2) * zoom_factor

        pred_class_colors = {
            0: (0, 150, 255),      # Bright Blue - regular filopodia
            1: (0, 255, 150),      # Blue-Green - baby filopodia
            2: (144, 238, 144),    # Light green - fallback class
        }

        if bounding_box:
            for i in range(len(x2)):
                pred_color = pred_class_colors.get(pred_classes[i], (255, 165, 0))  # Default orange
                x0 = (x2[i] - w2[i] / 2) * scalex
                x1 = (x2[i] + w2[i] / 2) * scalex
                y0 = (y2[i] - h2[i] / 2) * scaley
                y1 = (y2[i] + h2[i] / 2) * scaley 
                start_point = (int(x0), int(y0))
                end_point = (int(x1), int(y1))
                cv2.rectangle(image, start_point, end_point, color=pred_color, thickness=1)
        
       # drawing of the midpoints of the predicted points with enumeration
        mid_points = np.c_[(np.array(x2) * scalex), (np.array(y2) * scaley)]
        
        for i, mitte in enumerate(mid_points): 
            pred_color = pred_class_colors.get(pred_classes[i], (255, 165, 0))  # Default orange
            cv2.circle(image, (int(mitte[0]), int(mitte[1])), 1 if is_numeric_filename else  2, color=pred_color, thickness=1 if is_numeric_filename else 2)
            
            # Add enumeration text next to the point
            if enumerate_predictions:
                text = str(i)
                text_position = (int(mitte[0]) + 5, int(mitte[1]) - 5)
                cv2.putText(image, text, text_position, font, font_scale, font_color, font_thickness)
        
     # Add a legend if the picture has enough pixels for displaying the legend
    min_size = 250  # Minimum size in pixels to display the legend

    if scalex > min_size and scaley > min_size:  # otherwise the picture is too small to write in it.
        legend_x, legend_y = 10, 10  # Starting point of the legend
        font_legend = cv2.FONT_HERSHEY_TRIPLEX
        font_scale_legend = 0.6
        font_color_legend = (255, 255, 255)  # White color
        thickness_legend = 1
        
        cv2.putText(image, 'Legend:', (legend_x, legend_y + 20), font_legend, font_scale_legend, font_color_legend, thickness_legend)
        
        # Count classes in current image
        unique_classes = set(classes) if classes else set()
        legend_offset = 40
        
        # Show manual points by class
        for cls in sorted(unique_classes):
            color = class_colors.get(cls, (0, 255, 0))
            cv2.circle(image, (legend_x + 10, legend_y + legend_offset), 3, color, -1)
            
            if cls == 0:
                class_name = "Manual Filopodia"
            elif cls == 1:
                class_name = "Baby Filopodia"
            else:
                class_name = f"Class {cls}"
                
            if enumerate_manual and cls in unique_classes:
                class_name += " (num.)"
            
            cv2.putText(image, class_name, (legend_x + 30, legend_y + legend_offset + 5), 
                       font_legend, font_scale_legend, font_color_legend, thickness_legend)
            legend_offset += 20
        
        # Show predicted points if present
        if pred_label_path is not None:
            unique_pred_classes = set(pred_classes) if pred_classes else set()
        
            for cls in sorted(unique_pred_classes):
                pred_color = pred_class_colors.get(cls, (255, 165, 0))
                cv2.circle(image, (legend_x + 10, legend_y + legend_offset), 3, pred_color, -1)

                if cls == 0:
                    pred_class_name = "Predicted Filopodia"
                elif cls == 1:
                    pred_class_name = "Predicted Baby Filopodia"
                else:
                    pred_class_name = f"Predicted Class {cls}"

                if enumerate_predictions:
                    pred_class_name += " (enumerated)"

                cv2.putText(image, pred_class_name, (legend_x + 30, legend_y + legend_offset + 5), 
                           font_legend, font_scale_legend, font_color_legend, thickness_legend)
                legend_offset += 20

            # Bounding box legend
            if bounding_box:
                hitbox_x, hitbox_y = legend_x, legend_y + legend_offset
                text = "Bounding Box"
                (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness_legend)
                hitbox_width, hitbox_height = text_width + 10, text_height + 10
                cv2.rectangle(image, (hitbox_x, hitbox_y), (hitbox_x + hitbox_width, hitbox_y + hitbox_height), (255, 255, 255), 1)
                cv2.putText(image, text, (hitbox_x + 5, hitbox_y + hitbox_height - 5), font, font_scale, font_color, thickness_legend)

   # save the picture
    if output_path is not None: 
        cv2.imwrite(output, image)
        if show:
            print(f"Image saved: {output_path}")
   
   # show
    if show:
        print("")# print(f"your input is: filename= {filename}, image_path= {image_path}, label_path= {label_path}, output_path= {output_path}, show= {show}")
        plt.figure(frameon=False) #this is necessary to open each cell individually to not overwrite the previous shown image. 
        
        plt.imshow(image)

        # Remove all frame elements
        plt.axis('off')
        plt.gca().set_frame_on(False)
        # plt.gca().spines['top'].set_visible(False)
        # plt.gca().spines['right'].set_visible(False)
        # plt.gca().spines['bottom'].set_visible(False)
        # plt.gca().spines['left'].set_visible(False)
        # plt.gca().set_xticks([])
        # plt.gca().set_yticks([])

        # Remove padding and margins
        plt.tight_layout(pad=0)
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.margins(0, 0) 

        plt.show()

def apply_center_zoom(image, zoom_factor):
    """
    Apply center zoom to image
    input: image, <np.ndarray>: input image
            zoom_factor, <float>: zoom factor (1.2 = 20% zoom)

    returns: zoomed_image, <np.ndarray>:Zoomed image with same dimensions as input
             offset_x, <int>: X offset for coordinate transformation
             offset_y, <int>: Y offset for coordinate transformation
             scale_factor, <float>: Scale factor for coordinate transformation
    """
    h, w = image.shape[:2]
    
    # Calculate crop dimensions (smaller crop = more zoom)
    crop_w = int(w / zoom_factor)
    crop_h = int(h / zoom_factor)
    
    # Calculate center crop coordinates
    offset_x = (w - crop_w) // 2
    offset_y = (h - crop_h) // 2
    end_x = offset_x + crop_w
    end_y = offset_y + crop_h
    
    # Crop center region
    cropped = image[offset_y:end_y, offset_x:end_x]
    
    # Resize back to original dimensions
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    
    return zoomed, offset_x, offset_y, zoom_factor    
  
def transform_coordinates(x_coords, y_coords, offset_x, offset_y, zoom_factor, img_width, img_height):
    """
    Transform normalized coordinates for zoomed image
    inputs: x_coords, y_coords, <array>: Normalized coordinates (0-1)
            offset_x, offset_y, <int>: Crop offsets from zoom
            zoom_factor : <float>: Zoom factor used
            img_width, img_height : <int>: Original image dimensions
    returns: transformed_x, transformed_y, <array>: Transformed normalized coordinates
    """  
    # Convert to pixel coordinates
    x_pixel = np.array(x_coords) * img_width
    y_pixel = np.array(y_coords) * img_height
    
    # Apply zoom transformation
    # Subtract offset (move to crop space) then scale up
    x_transformed = (x_pixel - offset_x) * zoom_factor
    y_transformed = (y_pixel - offset_y) * zoom_factor
    
    # Convert back to normalized coordinates
    x_norm = x_transformed / img_width
    y_norm = y_transformed / img_height
    
    return x_norm, y_norm

#this class is used to store the values of a comparison between predicted and manual points over all pictures.
class statistix: 
    def __init__(self):
        self.num_pic = 0 
        self.total_manual_points = 0
        self.total_predicted_points = 0
        self.total_TP = 0 
        self.total_FP = 0
        self.total_FN = 0
        self.total_OD = 0
        self.total_NH = 0 # not-hit-points
        self.n_not_annotated_pics=0

        self.sensitivity = 0
        self.over_detection_rate = 0
        self.no_hit_point_rate = 0 
    
    #adds the values of one picture stored in a class stat_pic to the values of the whole statistic over all pictures. 
    def add_pic(self, stat_pic: "stat_pic"):
        self.num_pic += 1
        self.n_not_annotated_pics += stat_pic.annotated_pic
        self.total_manual_points += stat_pic.manual_p
        self.total_predicted_points += stat_pic.pred_p   
        self.total_TP += stat_pic.TP
        self.total_FP += stat_pic.FP
        self.total_FN += stat_pic.FN
        self.total_OD += stat_pic.OD
        self.total_NH += stat_pic.NH
        self.FP = self.total_NH + self.total_OD

        self.sensitivity = self.total_TP / self.total_manual_points if self.total_manual_points > 0 else 0
        self.over_detection_rate = self.total_OD / self.total_manual_points if self.total_manual_points > 0 else 0
        self.no_hit_point_rate = self.total_NH / self.total_predicted_points if self.total_predicted_points > 0 else 0 

        #self.sensitivity = (self.num_pic-1)/self.num_pic * self.sensitivity + 1/self.num_pic * stat_pic.sensitivity for big data this might be better.

    def x_get_values(self):
        return  self.n_not_annotated_pics, self.sensitivity, self.over_detection_rate, self.no_hit_point_rate
        
    def print_values(self):
        print("\n Number of pictures: ", self.num_pic, "Number of not annotated pictures:", self.n_not_annotated_pics, ", Sensitivity: ", round(self.sensitivity,6), ", over detection rate: ", round(self.over_detection_rate,6), ", no-hit-point-rate: ", round(self.no_hit_point_rate,6),"\n")

#this class is used to store the values of a comparison between predicted and manual points for one picture.
class stat_pic(statistix):
    def __init__(self):
        self.pred_p = 0 # amount of predicted points 
        self.manual_p = 0 # amount of manual points
        self.TP = 0 # true positives
        self.FP = 0 # false positives
        self.FN = 0 # false negatives 
        self.OD = 0 #overdetected points 
        self.NH = 0 #not hit points
        self.sensitivity = 0
        self.annotated_pic= 0
        self.matches= [] # to store the matches between predicted and manual points.
        self.FPs = [] # to store the False Positives (predicted points that are not matched to manual points)
        self.FNs = [] # to store the False Negatives (manual points that are not matched to predicted points)


    def set_0(self,man):
        self.pred_p = 0
        self.manual_p = man
        self.TP = 0
        self.FP = 0
        self.FN = 0
        self.OD = 0
        self.NH = 0
        self.sensitivity = 0
        self.annotated_pic= 0
        self.matches= [] # to store the matches between predicted and manual points.
        self.FPs = [] # to store the False Positives (predicted points that are not matched to manual points)
        self.FNs = [] # to store the False Negatives (manual points that are not matched to predicted points)

    #calculates the values of a comparison between predicted and manual points for one picture. 
    def calculate(self, distance_matrix, accepted_distance):
        self.pred_p = distance_matrix.shape[1]
        self.manual_p = distance_matrix.shape[0]
        if self.manual_p == 0:
            raise ValueError("There are no manual points in this picture.")
        
        # Initialize arrays to track assignments
        pred_assigned = np.zeros(self.pred_p, dtype=bool)  # Track which predictions are assigned
        manual_matched = np.zeros(self.manual_p, dtype=bool)  # Track which manual points are matched
        
        # Find all valid matches (within accepted distance)
        valid_matches = []
        for i in range(self.manual_p):
            for j in range(self.pred_p):
                if distance_matrix[i, j] < accepted_distance:
                    valid_matches.append((i, j, distance_matrix[i, j]))

        # Sort matches by distance (shortest first)
        valid_matches.sort(key=lambda x: x[2])

        # Assign predictions to manual points (greedy approach - shortest distance first)
        remaining_matches = []
        for manual_idx, pred_idx, dist in valid_matches:
            # If both manual point and prediction are still available
            if not manual_matched[manual_idx] and not pred_assigned[pred_idx]:
                # This is a True Positive
                self.TP += 1
                manual_matched[manual_idx] = True
                pred_assigned[pred_idx] = True
                self.matches.append((manual_idx, pred_idx, dist))
            else:
                # Keep track of matches that couldn't be assigned as TP
                remaining_matches.append((manual_idx, pred_idx, dist))
    

        

        # All remaining valid matches are Over Detections
        # (predictions within accepted distance but not assigned as TP)
        used_pred_for_od = set()
        for manual_idx, pred_idx, dist in remaining_matches:
            if pred_idx not in used_pred_for_od:
                self.OD += 1
                pred_assigned[pred_idx] = True
                used_pred_for_od.add(pred_idx)
                self.FPs.append(pred_idx)

        # Count False Negatives (manual points that weren't matched)
        self.FN = np.sum(~manual_matched)
        self.FNs = np.where(~manual_matched)[0].tolist()  # Indices of manual points that were not matched
        
        # Count No Hits (predictions not assigned to anything)
        self.NH = np.sum(~pred_assigned)
        self.FPs += np.where(~pred_assigned)[0].tolist()  # Indices of predictions that were not matched

        self.FP = self.NH + self.OD 

        if self.manual_p > 0: 
            self.sensitivity = self.TP / self.manual_p
        else: 
            self.sensitivity = 0 
            raise ValueError("There are no manual points in this picture.")
    
    def set_annotated(self):
        self.annotated_pic = 1 # in case the picture is not fully annotated. 
        
    def get_values(self):
        return self.TP, self.FP, self.FN, self.OD, self.NH, self.sensitivity, self.pred_p, self.manual_p, self.annotated_pic

    def get_matches(self):
        return self.matches
    
    def get_FPs(self):
        return self.FPs
    
    def get_FNs(self):
        return self.FNs 
    
    def print_values(self):
        if self.annotated_pic == 0: 
            print("TP: ", round(self.TP,5), ", FP: ", self.FP, ", FN: ", self.FN, ", OD: ", self.OD, ", NH: ", self.NH, ", Sensitivity: ", round(self.sensitivity,6), ", predicted points: ", self.pred_p, ", manual points: ", self.manual_p)


def rotate_coord(x, y, angle):
    """
    rotate coordinates by angle, angle in rad
    """
    return x*np.cos(angle) - y*np.sin(angle), x*np.sin(angle) + y*np.cos(angle)

# write train and valid file: (90% train, 10% validation)
def write_train_valid(
    directory="./data/custom_rot", 
    val=0.1, # amount of data in the validation set
    cust_only=True, # can the validation set contain custom data? 
    seed=42):
        
    f1 = open(directory + "/train.txt", "w")
    f2 = open(directory + "/valid.txt", "w")
    allim = glob.glob(root_dir= directory + '/images', pathname='*')
    np.random.seed(seed)
    np.random.shuffle(allim)
    nrep = len(allim)
    print("total amount of images: ", nrep, "validation amount: ", round(val*nrep), "training amount: ", round((1-val)*nrep)) 

    if cust_only:
        custom_data = glob.glob(root_dir = directory + '/images', pathname='R[0-9]*_P[0-9]*_*.jpg')
        
        np.random.shuffle(custom_data)
        for c in range(int(nrep)):
            if c < (1-val)*nrep:
                f1.write(directory + "/images/" + allim[c] + "\n")
            else:
                f2.write(directory + "/images/" + allim[c] + "\n")
    else:
        for c in range(int(nrep)):
            if c < 0.9*nrep:
                f1.write(directory + "/images/" + allim[c] + "\n")
            else:
                f2.write(directory + "/images/" + allim[c] + "\n")

    f1.close()
    f2.close()
    return nrep, val, cust_only


def detect_picture(filename="R1_P35_8_90",
                   img_path = "./data/custom_rot/images",
                   pred_label_path = "./data/custom_rot/predicted_labels2",
                   model = None, #models.load_model("config/yolov3-tiny-custom.cfg", "data/custom_philo_generated/checkpoints100/yolov3_ckpt_100.pth"),
                   conf_thres=0.01,
                   nms_thres=0.1,
                   accepted_distance = 15, # how many pixels are allowed between annotated and predicted point to be wrong?
                   stat_all_pics= None, # for statistics is there an statistix object to store over every picture? 
                   output=None, # for visualisation: where should we store the visualized picture? None is possible! 
                   bounding_box = False, # for visualisation: should we show the bounding box?
                   show = True,
                   ac_d = None):

   #catching common errors
    if filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.txt'): #check if the filename got also its ending. 
        filename= filename[:-len('.jpg')]

    pic_path= f"{img_path}/{filename}.jpg"

    if pred_label_path.endswith('.txt'):
        raise TypeError("in the variable pred_label_path should contain only the directory not specific files.")
    
    if not os.path.exists(pred_label_path) and not None: 
        os.makedirs(pred_label_path)
        if show:  
            print(f"created the output reposistory: {pred_label_path}") 

    if img_path.endswith('.txt'):
        raise TypeError("in the variable img_path should contain only the directory not specific files.")

    if not os.path.exists(pic_path):
            raise FileNotFoundError(f"Bild nicht gefunden: {pic_path}")

   #statistics inizialisation: 
    stat = stat_pic() #create a statistic object for one pic 

    if 'R3' not in filename: # heel filopodia are not annotated in the R3 manual data (this data is incomplete) 

       #load the image
        img = cv2.imread(pic_path)#.split('\n')[0]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

       #get the absolute heights and widths of the image to scale the relative numbers back to the original size
        img_height, img_width =img.shape[0], img.shape[1]
        
       #creates the label path to the given image_path
        original_label_path = (pic_path.split('.jpg')[0] + '.txt').replace('images', 'labels')
        
       #load manual labels
        original_labels = np.genfromtxt(original_label_path, delimiter=' ')

   #load coordinates: 
       #put the relative coordinates back to absolute coordinates depending on their rotation:
        pos_man = np.c_[original_labels[:, 1] * img_width, original_labels[:, 2] * img_height]           
        
        boxes = detect.detect_image(model, img, conf_thres=conf_thres, nms_thres=nms_thres)
        if len(boxes) <= 0: 
            print(f"box: no predicted points in {filename}") #raising no error to not desturb the training loops. 
            stat.set_0(man=len(pos_man))
            if stat_all_pics is not None: 
                stat_all_pics.add_pic(stat)
            return stat_all_pics
            
        boxes=np.round(boxes,decimals=2)
        
        pos_pred = np.c_[(boxes[:, 0] + boxes[:, 2])/2, (boxes[:, 1] + boxes[:, 3])/2] #recalculation of the midpoints of the coordinates
        
       #store the predicted coordinates in a pred_label file: 
        predicted_labels = np.zeros((pos_pred.shape[0], 5))
        predicted_labels[:, 0] = boxes[:,5]  # Copy class labels
        predicted_labels[:, 2] = (boxes[:, 1] + boxes[:, 3]) / (2 * img_height) # Normalize x_center and y_center
        predicted_labels[:, 1] = (boxes[:, 0] + boxes[:, 2]) / (2 * img_width)
        predicted_labels[:, 3] = (boxes[:, 2] - boxes[:, 0]) / img_width # Normalize width and height
        predicted_labels[:, 4] = (boxes[:, 3] - boxes[:, 1]) / img_height

       #save the predicted labels in a new file
        if pred_label_path is None:
            pred_label_path = original_label_path.replace('labels', 'predicted_labels')
        else: 
            if not os.path.exists(pred_label_path):
                print(f"Directory created: {pred_label_path}")
            
            pred_label_path_file = os.path.join(pred_label_path, filename) + '.txt'
        
       # Save predicted labels to a new file this way to influence the float length. 
        with open(pred_label_path_file, 'w') as f: 
            for row in predicted_labels:
                f.write(f"{int(row[0])} {row[1]:.6f} {row[2]:.6f} {row[3]:.2f} {row[4]:.2f}\n") #lets round the predicted coordinates.
    
        if show: 
            print(filename)
            #print(f"Predicted labels saved: {pred_label_path_file}") ### evtl. weglassen man muss nicht alles anzeigen. 
    
    #let's do the statistics:
        if not isinstance(stat_all_pics,statistix) and stat_all_pics is not None:
            raise TypeError("stat_all_pics has not the input of a statistix object")

        D = distance.cdist(pos_pred, pos_man, metric = 'euclidean') # distance matrix
        
        stat.calculate(D, accepted_distance)
        
        if stat_all_pics is not None: 
            stat_all_pics.add_pic(stat)
            
        if show: 
            stat.print_values() 

        if show and stat_all_pics is not None: 
            stat_all_pics.print_values()
        
        filename=f"{filename}.jpg"
        
        vis_picture(filename=filename,
                    image_path=img_path,
                    label_path= os.path.dirname(original_label_path),
                    pred_label_path=pred_label_path,
                    output_path=output, 
                    bounding_box=bounding_box,
                    show=show,
                    ac_d=ac_d)
                    
    else:
        if show: 
            print(f'{filename} is R3 data and not annotated')
            print()
        stat.set_annotated()
        if stat_all_pics is not None:
            stat_all_pics.add_pic(stat)

    return stat_all_pics

#time functions 

# recalculates time from the format d/h/m/s to seconds
def time_to_seconds(time_str):
    days, hours, minutes, seconds = 0, 0, 0, 0
    if 'd' in time_str:
        days = int(time_str.split('d')[0])
        time_str = time_str.split('d')[1]
    if 'h' in time_str:
        hours = int(time_str.split('h')[0])
        time_str = time_str.split('h')[1]
    if 'm' in time_str:
        minutes = int(time_str.split('m')[0])
        time_str = time_str.split('m')[1]
    if 's' in time_str:
        seconds = int(time_str.split('s')[0])
    return days * 86400 + hours * 3600 + minutes * 60 + seconds

def clean_time_str(time_str):
    return time_str.replace('/', '')

# recalculates time from seconds to the format d/h/m/s
def seconds_to_time(seconds):
    days = int(seconds // 86400)
    seconds %= 86400
    hours = int(seconds // 3600)
    seconds %= 3600
    minutes = int(seconds // 60)
    seconds = round(seconds % 60, 2)
    return f"{days}d/{hours}h/{minutes}m/{seconds}s"

# cleans df and gives the wanted columns in the right format
def read_and_clean_csv(file_path):
    df = pd.read_csv(file_path)
    df['training_time'] = df['training_time'].apply(clean_time_str)
    df['ev_time'] = df['ev_time'].apply(clean_time_str)
    df['training_time_seconds'] = df['training_time'].apply(time_to_seconds)
    df['ev_time_seconds'] = df['ev_time'].apply(time_to_seconds)
    return df

### testing

#example of using the function vis_picture:
#vis_picture(filename="R6_P25_8" , output_path="output", show=True,bounding_box=False)#label_path="../../yolo_test/data/custom/labels",
#vis_picture() pred_label_path="data/custom_philo_generated/predicted_labels"
#creating a testing environment for the statistic classes. 
#matrix=np.matrix([[13,14,33,60],[12,18,40,70],[19,19,100,70]])
#statistic = statistic()
#stat = stat_pic()
#stat.calculate(matrix, 15)
#stat.print_values()
#statistic.add_pic(stat)
#statistic.print_values()
#statistic.add_pic(stat)
#statistic.print_values()

#example of using the the statistic class: 
# matrix=np.matrix([[13,14,33,60],[12,18,40,70],[19,19,100,70]])
# statistic = statistic()
# stat = stat_pic()
# stat.calculate(matrix, 15)
# stat.print_values()
# statistic.add_pic(stat)
# statistic.print_values()
# statistic.add_pic(stat)
# statistic.print_values()