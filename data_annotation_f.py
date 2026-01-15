# Vinzent Aschir 
# 27/09/2025

# this script contains the functions implementations that were needed to create the interactive Annotation pipeline. 
import os
import csv
import re 
import cv2 
import numpy as np
from tools import apply_center_zoom, transform_coordinates, rotate_coord 
import matplotlib.pyplot as plt
plt.ion()

# function to handle the user input and return a list of indices. 
def get_indices_input(operation_type="deletion"):
    """
    Get user input for indices with validation and confirmation
    input: operation_type, <string>: Type of operation ("deletion", "transmission", or custom message)
    Returns: <list> of unique sorted indices, empty list if cancelled
    """
    # Set operation-specific messages
    if operation_type.lower() == "deletion":
        prompt_msg = "enter the indices you want to delete:"
        final_msg = "Final deletion list:"

    elif operation_type.lower() == "transmission":
        prompt_msg = "enter the indices you want to transmit:"
        final_msg = "Final transmission list:"
    else:
        prompt_msg = f"enter the indices for {operation_type}:"
        final_msg = f"Final {operation_type} list:"
    
    new_indices = []
    invalid_parts = []
    reask=True
    print("You can stop the input-loop by entering: no, n, stop or quit")
    print("Enter indices separated by commas, or single indices:")
    
    while reask: 
        user_input = input(prompt_msg)

        # Stop the loop
        if user_input.lower().strip() in ["no", "n", "stop", "quit"]:
            reask = False
            break

        # Skip empty input
        if user_input.strip() == "":
            continue

        # Process the input
        if "," in user_input or " " in user_input:
            # Handle comma-separated input
            user_input = user_input.replace(" ", ",")
            user_input = user_input.replace(",,", ",")  # Remove double commas
            parts = user_input.split(',')  

            for part in parts:
                if part:  # Only process non-empty parts
                    try:
                        new_indices.append(int(part))
                    except ValueError:
                        invalid_parts.append(part)

            # Show feedback
            if invalid_parts:
                print(f"Ignoring invalid entries: {invalid_parts}")
                
        else:
            # Handle single input
            try:
                new_index = int(user_input.strip())
                try:
                    new_indices.append(new_index)
                except ValueError:
                    invalid_parts.append(part)
                    continue

                print(f"Added index: {new_index}")
            except ValueError:
                print(f"Ignoring invalid input: '{user_input.strip()}'")

    # Process accumulated indices
    if new_indices:
        print(f"Total indices so far: {new_indices}")
        unique_indices = sorted(list(set(new_indices)))
        return unique_indices
    
#function to transmit correct precitions to the manual annotation: 
def transmit_annotation(pred_label_file, man_label_file, trans_list, output=None):
    '''this function transmits the annotations chosen per indices from the pred_label_file to man_label_file (yolo-format).
    input: pred_label_file, <path-file> the path from where to choose the annotations per indice (.txt)
            man_label_file, <path-file> the path from the manual label file, where to add the annotations. (.txt)
            trans_list, <list:int> a list of indexes indicating which annotations to transmit from pred to man. 
            output, <path-file> where to store the new annotated data.
    return: None
    '''
    # Error handling: 
    if not pred_label_file.endswith('.txt'):
        pred_label_file += '.txt'
    if not man_label_file.endswith('.txt'):
        man_label_file += '.txt'
    
    # Set output file to input file if not specified
    if output is None:
        output = man_label_file

    if not os.path.exists(pred_label_file):
        raise FileNotFoundError(f"Predicted label file not found: {pred_label_file}")
    if not os.path.exists(man_label_file):
        raise FileNotFoundError(f"Manual label file not found: {man_label_file}")

    with open(pred_label_file, "r") as pred_file:
        pred_lines = pred_file.readlines()

    # Check for invalid indices
    max_index = len(pred_lines) - 1
    if max_index < 0:
        raise ValueError(f"Predicted label file is empty: {pred_label_file}")
    
    invalid_indices = [idx for idx in trans_list if idx < 0 or idx > max_index]
    if invalid_indices:
        raise IndexError(f"Invalid indices: {invalid_indices}. Valid range: 0-{max_index}")

    # Read existing manual labels
    with open(man_label_file, "r") as man_file:
        man_lines = man_file.readlines()

    # Get selected predicted lines
    selected_pred_lines = []

    for idx in trans_list:
        selected_pred_lines.append(pred_lines[idx])
    
    combined_lines = man_lines + selected_pred_lines

    # Write combined result to output file
    with open(output, 'w') as f:
        f.writelines(combined_lines)
    
    print(f"Transmitted {len(trans_list)} annotations from {pred_label_file} to {output}")

# function to delete annotation by index. 
def delete_label(label_file, del_list, output_file=None): 
    '''This function should delete the rows in label_file. and stores the result in output-file
    input: label_file, <dir> .txt: the labels in yolo format to be edited. 
            list, <list:int> list of integers that indicate which rows should be deleted. 
            output_file, <dir>: the specification where and how to save the edited labels. 
    return: None   
    '''
    print(label_file)

    # Error handling: 
    if not label_file.endswith('.txt'):
        label_file += '.txt'
    
    # Set output file to input file if not specified
    if output_file is None:
        output_file = label_file

    # Check if input file exists
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Label file not found: {label_file}")

    with open(label_file, "r") as file:
        lines = file.readlines() 

    # Check for invalid indices
    max_index = len(lines) - 1
    invalid_indices = [idx for idx in del_list if idx < 0 or idx > max_index]
    
    if invalid_indices:
        raise IndexError(f"Invalid line indices found: {invalid_indices}. Valid range is 0 to {max_index}")
    
    # Filter out the lines to delete
    filtered_lines = [line for i, line in enumerate(lines) if i not in del_list]
    
    with open(output_file, 'w') as f:
        f.writelines(filtered_lines)

def change_classes(label_file, class_list, output_file=None, cl=1):
    '''
    This function changes the class labels (first column) to cl for specified line indices in a YOLO format label file.
    
    Input: 
        label_file, <str>: path+file to the labels in yolo format to be edited (.txt)
        class_list, <list:int>: list of line indices where class should be changed to 1
        output_file, <str>: optional path where to save the edited labels. If None, overwrites input file

    Return: None
    '''
    
    # Error handling: ensure .txt extension
    if not label_file.endswith('.txt'):
        label_file += '.txt'

    if output_file is None:
        output_file = label_file
    elif not output_file.endswith('.txt'):
        output_file += '.txt'

    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Label file not found: {label_file}")

    # Read the file
    with open(label_file, "r") as file:
        lines = file.readlines()

    if not lines:
        raise ValueError(f"Warning: Label file is empty: {label_file}")

    # Check for invalid indices
    max_index = len(lines) - 1
    invalid_indices = [idx for idx in class_list if idx < 0 or idx > max_index]
    
    if invalid_indices:
        raise IndexError(f"Invalid line indices found: {invalid_indices}. Valid range is 0 to {max_index}")

    # Process each line
    modified_lines = []
    changes_made = 0
    
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:  # Skip empty lines
            modified_lines.append(line + '\n')
            continue
            
        parts = line.split()
        
        if len(parts) < 5:
            print(f"Warning: Line {i} has insufficient data ({len(parts)} parts): {line}")
            modified_lines.append(line + '\n')
            continue
        
        # Change class to cl if index is in class_list
        if i in class_list:
            original_class = parts[0]
            parts[0] = f'{cl}'  # Change class to cl
            changes_made += 1

        # Reconstruct the line
        modified_line = ' '.join(parts) + '\n'
        modified_lines.append(modified_line)

    # Write the modified content to output file
    with open(output_file, 'w') as f:
        f.writelines(modified_lines)
    
    # print(f"Successfully changed {changes_made} class labels to 1")
    print(f"Modified file saved to: {output_file}")

# function to manually annotate in images. 
def manual_annotation_external_window(filename, image_path, label_path=None, output_path=None, zoom=1.4):
    """
    Interactive manual annotation tool with external popup window
    Click on image to add annotations, use buttons or keys to control
    Green styling to match vis_picture()
    Mouse wheel zoom controls
    """
    if filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.txt'): 
        filename = filename[:-4]
    
    # Check if image file exists
    image_file = f"{image_path}/{filename}.jpg"
    
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"❌ Error: Image file not found: {image_file}")

    # Load original image for zoom calculations
    original_image = cv2.imread(image_file)
    if original_image is None:
        raise ValueError(f"❌ Error: Could not load image: {image_file}")
    
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    original_scaley, original_scalex = original_image.shape[:2]
    
    # Current zoom state
    current_zoom = zoom
    current_offset_x, current_offset_y = 0, 0
    current_zoom_factor = 1.0
    mouse_x, mouse_y = original_scalex // 2, original_scaley // 2
    
    def update_image():
        """Update the displayed image with current zoom"""
        nonlocal image, current_offset_x, current_offset_y, current_zoom_factor
        
        if current_zoom > 1.0:
            image, current_offset_x, current_offset_y, current_zoom_factor = apply_center_zoom(original_image, current_zoom)
        else:
            image = original_image.copy()
            current_offset_x, current_offset_y, current_zoom_factor = 0, 0, 1.0
        
        return image
    
    # Initialize with starting zoom
    image = update_image()
    
    # Load existing annotations
    existing_annotations = []
    if label_path:
        label_file = f"{label_path}/{filename}.txt"
        if os.path.exists(label_file):
            with open(label_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        x_norm = float(parts[1])
                        y_norm = float(parts[2])
                        existing_annotations.append((x_norm * original_scalex, y_norm * original_scaley))
    
    def transform_existing_annotations():
        """Transform existing annotations for current zoom level"""
        if current_zoom_factor > 1.0:
            # Convert pixel coordinates to normalized
            x_coords = [x / original_scalex for x, y in existing_annotations]
            y_coords = [y / original_scaley for x, y in existing_annotations]

            x_norm, y_norm = transform_coordinates( # in tools.py function
                x_coords, y_coords, 
                current_offset_x, current_offset_y, current_zoom_factor,
                original_scalex, original_scaley
            )
            # Convert back to pixel coordinates for display
            zoomed_annotations = [(x * original_scalex, y * original_scaley) 
                                 for x, y in zip(x_norm, y_norm)]
            return zoomed_annotations
        return existing_annotations
    
    new_points_original = []  # Store in original image coordinates
    
    def onclick(event):
        nonlocal new_points_original, mouse_x, mouse_y
        if event.inaxes and event.button == 1:  # Left click
            x_click, y_click = event.xdata, event.ydata
            
            # Convert click coordinates back to original image coordinates
            if current_zoom_factor > 1.0:
                x_original = (x_click / current_zoom_factor) + current_offset_x
                y_original = (y_click / current_zoom_factor) + current_offset_y
            else:
                x_original = x_click
                y_original = y_click
            
            # Store in original coordinates
            new_points_original.append((x_original, y_original))
            
            # Draw new point in GREEN
            event.inaxes.plot(x_click, y_click, 'o', color='lime', markersize=8, 
                            markeredgecolor='darkgreen', markeredgewidth=1)
            
            # Add number annotation 
            event.inaxes.annotate(str(len(new_points_original)), 
                                (x_click, y_click), 
                                xytext=(5, -5), 
                                textcoords='offset points',
                                color='white',
                                fontweight='normal',
                                fontsize=10,
                                bbox=dict(boxstyle="round,pad=0.2", facecolor='black', alpha=0.7))
            
            fig.canvas.draw()
            print(f"Added point {len(new_points_original)}: Original({x_original:.1f}, {y_original:.1f})")
    
    def transform_new_points():
        """Transform new points for current zoom level"""
        if current_zoom_factor > 1.0:
            # Convert pixel coordinates to normalized
            x_coords = [x / original_scalex for x, y in new_points_original]
            y_coords = [y / original_scaley for x, y in new_points_original]

            # Use tools.py function
            x_norm, y_norm = transform_coordinates(
                x_coords, y_coords, 
                current_offset_x, current_offset_y, current_zoom_factor,
                original_scalex, original_scaley
            )
            # Convert back to pixel coordinates for display
            zoomed_new_points = [(x * original_scalex, y * original_scaley) 
                                for x, y in zip(x_norm, y_norm)]
            return zoomed_new_points
        return new_points_original
    
    def on_scroll(event):
        """Handle mouse wheel scrolling for zoom"""
        nonlocal current_zoom
        
        if event.inaxes:
            # Zoom in/out based on scroll direction
            if event.button == 'up':  # Scroll up = zoom in
                current_zoom = min(current_zoom * 1.15, 10.0)

            elif event.button == 'down':  # Scroll down = zoom out
                current_zoom = max(current_zoom / 1.15, 1.0)
                
            update_image()
            redraw_plot()
    
    def onkey(event):
        nonlocal new_points_original, current_zoom
        
        if event.key == 'q':
            plt.close(fig)
        elif event.key == 'u' and new_points_original:  # Undo last point
            new_points_original.pop()
            redraw_plot()
            print(f"Undid last point. Total points: {len(new_points_original)}")
        elif event.key == 'l':  # Save
            save_annotations()
            plt.close(fig)
        elif event.key == '0':  # Reset zoom
            current_zoom = 1.0
            update_image()
            redraw_plot()
            print("Reset zoom to 1.0x")
    
    def redraw_plot():
        nonlocal image
        image = update_image()
        transformed_existing = transform_existing_annotations()
        transformed_new = transform_new_points() 
        
        ax.clear()
        ax.imshow(image)
        
        # Redraw existing annotations in GREEN
        for i, (x_ex, y_ex) in enumerate(transformed_existing):
            ax.plot(x_ex, y_ex, 'o', color='lime', markersize=6, 
                   markeredgecolor='darkgreen', markeredgewidth=1, 
                   label='Existing' if i == 0 else "")
        
        # Redraw new points with transformation
        for i, (x_new, y_new) in enumerate(transformed_new):
            ax.plot(x_new, y_new, 'o', color='lime', markersize=8, 
                   markeredgecolor='darkgreen', markeredgewidth=2)
            ax.annotate(str(i+1), (x_new, y_new), xytext=(5, -5), 
                       textcoords='offset points', color='white', 
                       fontweight='normal', fontsize=10,
                       bbox=dict(boxstyle="round,pad=0.2", facecolor='black', alpha=0.7))
        
        zoom_text = f" (ZOOM {current_zoom:.1f}x)" if current_zoom > 1.0 else ""
        ax.set_title(f"Manual Annotation: {filename}{zoom_text} - Click to add points")
        if transformed_existing:
            ax.legend()
        
        # Add instructions
        ax.text(0.02, 0.98, "Mouse wheel: Zoom, u=undo, l=save, q=quit, 0=reset, s=save image", 
               transform=ax.transAxes, fontsize=10, 
               bbox=dict(boxstyle="round", pad=0.3, facecolor='yellow', alpha=0.8),
               verticalalignment='top')
        
        fig.canvas.draw()
    
    def save_annotations():
        if not new_points_original:
            print("No new annotations to save.")
            return

        # Use original coordinates for saving
        annotations_to_add = []
        for x_original, y_original in new_points_original:
            # Convert to normalized YOLO coordinates
            x_norm = x_original / original_scalex
            y_norm = y_original / original_scaley
            
            # Use standard bounding box size
            bbox_size = 0.06
            annotations_to_add.append(f"0 {x_norm:.6f} {y_norm:.6f} {bbox_size} {bbox_size}")
        
        # Determine output file
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            output_file = f"{output_path}/{filename}.txt"
            print(f"Output path specified. Saving to: {output_file}")
        else:
            output_file = f"{label_path}/{filename}.txt" if label_path else f"{filename}.txt"
            
        # Load existing annotations
        existing_lines = []
        if label_path and os.path.exists(f"{label_path}/{filename}.txt"):
            with open(f"{label_path}/{filename}.txt", "r") as f:
                existing_lines = [line.strip() for line in f if line.strip()]
        
        # Combine and save
        with open(output_file, "w") as f:
            for line in existing_lines:
                f.write(line + "\n")
            for annotation in annotations_to_add:
                f.write(annotation + "\n")
        
        print(f"Saved new annotations to {output_file}")
        print(f"Total annotations in file: {len(existing_lines) + len(annotations_to_add)}")
    
    # Create the plot
    print(f"📍 Opening cell: {filename}")
    print("Controls:")
    print("  - Left click: Add point")
    print("  - Mouse wheel: Zoom in/out")
    print("  - 'u' key: Undo last point")
    print("  - 'l' key: Save and close")
    print("  - 's' key: Save image with points")
    print("  - 'q' key: Quit without saving")
    print("  - '0' key: Reset zoom")
    
    # Create matplotlib figure
    fig, ax = plt.subplots(figsize=(20, 16))
    
    # Make the window fullscreen or maximize it
    manager = fig.canvas.manager
    try:
        # Try to maximize window (works with TkAgg backend)
        manager.window.wm_state('zoomed')  # Windows
        # manager.window.state('zoomed')   # Alternative for some systems
    except:
        try:
            # Alternative method for maximizing
            manager.resize(*manager.window.maxsize())
        except:
            # Fallback: just make it large
            manager.window.wm_geometry("1600x1200+100+50")  # width x height + x_offset + y_offset

    # Remove margins and make image fill the window better
    plt.subplots_adjust(left=0.02, bottom=0.02, right=0.98, top=0.95)
    
    # Initial plot
    transformed_existing = transform_existing_annotations()
    ax.imshow(image)
    
    # Show existing annotations in GREEN
    for i, (x_ex, y_ex) in enumerate(transformed_existing):
        ax.plot(x_ex, y_ex, 'o', color='lime', markersize=8, 
               markeredgecolor='darkgreen', markeredgewidth=2, 
               label='Existing' if i == 0 else "")
    
    zoom_text = f" (ZOOM {current_zoom:.1f}x)" if current_zoom > 1.0 else ""
    ax.set_title(f"Manual Annotation: {filename}{zoom_text} - Click to add points", fontsize=14)
    if transformed_existing:
        ax.legend(fontsize=12)
    
    # Add instructions
    ax.text(0.02, 0.98, "Mouse wheel: Zoom, u=undo, l=save, q=quit, 0=reset", 
           transform=ax.transAxes, fontsize=14, 
           bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.8),
           verticalalignment='top')
    
    # Connect events
    cid_scroll = fig.canvas.mpl_connect('scroll_event', on_scroll)
    cid_click = fig.canvas.mpl_connect('button_press_event', onclick)
    cid_key = fig.canvas.mpl_connect('key_press_event', onkey)
    
    plt.tight_layout(pad=1.0)

    # Show in external window and block execution
    plt.show(block=True)
    
    return new_points_original  # Return original coordinates

# function to rotate images and labels and save them to new files. 
def rotate_img_labels(input_labels_path, output_labels_path, 
                      input_img_path, output_img_path):
    """
    Create rotated versions (90°, 180°, 270°) of images and labels.
    Saves with suffixes _90, _180, _270 in YOLO format.

    inputs:
    -----------
    input_labels_path, <str>: Path to the original label files (.txt)
    output_labels_path, <str>: Path to write output labels (original + rotations)
    input_img_path, <str>: Path to the original images : without filename ending (.jpg)
    output_img_path, <str>: dir to write output images: without filename ending (original + rotations)
    
    returns: None
    """
    
    os.makedirs(output_labels_path, exist_ok=True)
    if output_img_path is not None and not os.path.exists(output_img_path):
        os.makedirs(output_img_path, exist_ok=True)

    imgs_written = 0
    labels_written = 0
    processed = 0
    skipped_missing_img = 0
    
    for label_filename in os.listdir(input_labels_path):
        if not label_filename.endswith('.txt'): # skip all non label files.
            continue  
            
        # without .txt for name changing
        base_name = label_filename[:-4]
        
        # Load original image
        img_path = os.path.join(input_img_path, f"{base_name}.jpg")
        if not os.path.exists(img_path):
            print(f"Warning: Image not found for {base_name}")
            skipped_missing_img += 1
            continue
            
        img = cv2.imread(img_path)
        img_height, img_width = img.shape[:2]
    
        # Read original labels
        label_path = os.path.join(input_labels_path, label_filename)
        with open(label_path, 'r') as infile:
            lines = infile.readlines()
        
        # Collect normalized coords (class_id, x, y, w, h)
        coords = []
        for line in lines:
            parts = line.strip().split()

            if len(parts) < 3 or len(parts) > 5: # not a label file
                continue
            
            class_id = parts[0]
            x_center = float(parts[1])
            y_center = float(parts[2])

            try: 
                w = float(parts[3])  # assuming square boxes
                h = float(parts[4])
            except:
                w = 0.06 # default box size if not provided
                h = 0.06
            
            coords.append((class_id, x_center, y_center, w, h))
        
        # === ORIGINAL  ===
        if output_img_path is not None and cv2.imwrite(os.path.join(output_img_path, f"{base_name}.jpg"), img):
            imgs_written += 1
            output_img_path = os.path.join(output_img_path, f"{base_name}.jpg")
            # save image in output path
            cv2.imwrite(output_img_path, img)

            # now the labels. 
        with open(os.path.join(output_labels_path, f"{base_name}.txt"), 'w') as f:
            for class_id, x, y,w, h in coords:
                f.write(f"{class_id} {x} {y} {w} {h}\n")
            labels_written += 1
        
        # === 90° ROTATION ===
        img_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        if output_img_path is not None and cv2.imwrite(os.path.join(output_img_path, f"{base_name}_90.jpg"), img_90):
            imgs_written += 1
            # rotate image
            img_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            output_img_path = os.path.join(output_img_path, f"{base_name}_90.jpg")
            
            # save image in output path
            cv2.imwrite(output_img_path, img_90)

        with open(os.path.join(output_labels_path, f"{base_name}_90.txt"), 'w') as f:
            for class_id, x_norm, y_norm, w, h in coords:
                # Denormalize to pixel coords (original W×H)
                x = x_norm * img_width
                y = y_norm * img_height
                # Rotation around imgage center
                x90, y90 = rotate_coord(x - img_width/2, y - img_height/2, np.pi/2)
                x90 += img_height/2
                y90 += img_width/2
                # Normalizing for rotated image
                f.write(f"{class_id} {x90/img_height} {y90/img_width} {h} {w}\n") # swap h and w
            labels_written += 1

        # === 180° ROTATION ===
        if output_img_path is not None:
            img_180 = cv2.rotate(img, cv2.ROTATE_180)
            if cv2.imwrite(os.path.join(output_img_path, f"{base_name}_180.jpg"), img_180):
                imgs_written += 1

        with open(os.path.join(output_labels_path, f"{base_name}_180.txt"), 'w') as f:
            for class_id, x_norm, y_norm, w, h in coords:
                x = x_norm * img_width
                y = y_norm * img_height
                # Rotation 180° around the image center
                x180, y180 = rotate_coord(x - img_width/2, y - img_height/2, np.pi)
                x180 += img_width/2
                y180 += img_height/2
                # normalization for 180° 
                f.write(f"{class_id} {x180/img_width} {y180/img_height} {w} {h}\n")
            labels_written += 1

        # === 270° ROTATION ===
        if output_img_path is not None:
            img_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if cv2.imwrite(os.path.join(output_img_path, f"{base_name}_270.jpg"), img_270):
                imgs_written += 1
        
        with open(os.path.join(output_labels_path, f"{base_name}_270.txt"), 'w') as f:
            for class_id, x_norm, y_norm, w, h in coords:
                x = x_norm * img_width
                y = y_norm * img_height
                # Rotation
                x270, y270 = rotate_coord(x - img_width/2, y - img_height/2, -np.pi/2)
                x270 += img_height/2
                y270 += img_width/2
                # Normalizing for rotated image (512×1024)
                f.write(f"{class_id} {x270/img_height} {y270/img_width} {h} {w}\n") #swap h and w
            labels_written += 1

        processed += 1
    
    print(f"Rotation complete: {processed} base files processed.")
    print(f"Written: {imgs_written} images, {labels_written} label files.")
    if skipped_missing_img:
        print(f"Skipped due to missing images: {skipped_missing_img}")
    print(f"Images saved to: {output_img_path}")
    print(f"Labels saved to: {output_labels_path}")
    

#editing table class:
class EditingTable: 
    def __init__(self, dir, csv_filename='table_custom.csv', csv_dir=None, filtern=False):
        """
        Initialize editing table for tracking file editing progress with baby annotation tracking
        """
        self.dir = dir

        # CSV location logic
        if csv_dir is None:
            self.csv_file = csv_filename  # Current working directory
        else:
            self.csv_file = os.path.join(csv_dir, csv_filename)

        self.data = []
        self.filenames = []

        # Get all .txt files from directory
        self._load_filenames(filtern=True)

        # Load existing CSV or create new one
        if os.path.exists(self.csv_file):
            self._load_data()
        else:
            self._create_new_csv()

    def _load_data(self):
        """Load data from existing CSV file with backward compatibility for anno_baby"""
        with open(self.csv_file, 'r', newline='') as file:
            reader = csv.DictReader(file)
            self.data = []
            for row in reader:
                # Convert string values back to boolean
                manual_check = row['manual_check_needed'].lower()
                if manual_check in ['none', 'null', '']:
                    manual_check_bool = False
                else:
                    manual_check_bool = manual_check == 'true'

                # ✅ Handle anno_baby column (backward compatibility)
                if 'anno_baby' in row:
                    anno_baby = row['anno_baby'].lower() == 'true'
                else:
                    anno_baby = False  # Default for existing files

                self.data.append({
                    'filename': row['filename'],
                    'edited': row['edited'].lower() == 'true',
                    'manual_check_needed': manual_check_bool,
                    'anno_baby': anno_baby  # ✅ Add anno_baby field
                })

        if any('anno_baby' not in row for row in self.data):
            print("Added anno_baby column to existing table")
            self._save_data()
            
    def _load_filenames(self, filtern=False):
        """Load all .txt filenames from directory"""
        if not os.path.exists(self.dir):
            raise FileNotFoundError(f"Directory not found: {self.dir}")
        
        if filtern: 
            pattern = r'^R\d+_P\d+_\d+\.txt$'
            all_files = os.listdir(self.dir)
            self.filenames = [f for f in all_files if re.match(pattern, f)]
            print(f"Found {len(self.filenames)} files matching pattern (excluding rotations)")
    
        else:
            self.filenames = [f for f in os.listdir(self.dir) 
                             if f.endswith('.txt')]

    def _create_new_csv(self):
        """Create new CSV file with all filenames including anno_baby"""
        self.data = []
        for filename in self.filenames:
            self.data.append({
                'filename': filename,
                'edited': False,
                'manual_check_needed': False,
                'anno_baby': False  # ✅ Default to not annotated
            })

        self._save_data()
        print(f"Created new editing table: {self.csv_file}")
        print(f"Added {len(self.filenames)} files to track")  

    def _save_data(self):
        """Save data to CSV file including anno_baby column"""
        with open(self.csv_file, 'w', newline='') as file:
            fieldnames = ['filename', 'edited', 'manual_check_needed', 'anno_baby']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            # Convert boolean to string for CSV storage
            csv_data = []
            for row in self.data:
                csv_data.append({
                    'filename': row['filename'],
                    'edited': str(row['edited']),
                    'manual_check_needed': str(row['manual_check_needed']),
                    'anno_baby': str(row['anno_baby']) 
                })
            writer.writerows(csv_data)

    def get_next_file(self):
        """Get next unedited file"""
        for row in self.data:
            if not row['edited']:
                return row['filename']
        print("All files have been edited. congratulations! <3")
        return None  # All files have been edited

    def get_next_baby_file(self):
        '''Get next file that has not been checked for baby-filopodia yet''' 
        for row in self.data:
            if not row['anno_baby']:
                return row['filename']      
        print("All files have been checked for baby-filopodia. congratulations! <3")
        return None  # All files have been checked for baby-filopodia   

    def mark_as_edited(self, filename, manual_check_needed=False, babies_annotated=False):
        """Mark file as edited with optional manual check and baby annotation flags"""
        for row in self.data:
            if row['filename'] == filename:
                row['edited'] = True
                row['manual_check_needed'] = manual_check_needed
                row['anno_baby'] = babies_annotated 
                print(f"Marked {filename} as edited (manual check: {manual_check_needed}, babies: {babies_annotated})")
                break
        else:
            print(f"Warning: {filename} not found in table")
        self._save_data() 

    def show_progress(self):
        """Show editing progress statistics including baby annotations"""
        total_files = len(self.data)
        edited_files = sum(row['edited'] for row in self.data)
        manual_check_needed = sum(row['manual_check_needed'] for row in self.data)
        babies_annotated = sum(row['anno_baby'] for row in self.data)  # ✅ Count baby annotations

        if total_files > 0:
            edited_percent = (edited_files / total_files) * 100
            baby_percent = (babies_annotated / total_files) * 100  # ✅ Calculate baby percentage
            
            print("\n" + "="*50)
            print("EDITING PROGRESS SUMMARY")
            print("="*50)
            print(f"Total files: {total_files}")
            print(f"Edited files: {edited_files}")
            print(f"Progress: {edited_percent:.1f}% completed")
            print(f"Babies annotated: {babies_annotated} ({baby_percent:.1f}%)")  # ✅ Show baby stats
            print(f"Manual checks needed: {manual_check_needed}")
            print(f"Remaining: {total_files - edited_files} files")
            print("="*50)
        else:
            print("No files found in table!")

    def get_all_filenames(self):
        """Return list of all filenames"""
        return self.filenames.copy()

    def get_unedited_files(self):
        """Return list of unedited filenames"""
        return [row['filename'] for row in self.data if not row['edited']]
    
    def mark_babies_annotated(self, filename, annotated=True):
        """Specifically mark baby annotation status for a file"""
        for row in self.data:
            if row['filename'] == filename:
                row['anno_baby'] = annotated
                print(f"Updated baby annotation status for {filename}: {annotated}")
                break
        else:
            print(f"Warning: {filename} not found in table")
        self._save_data()

    def reset_file(self, filename):
        """Reset a file to unedited status"""
        for row in self.data:
            if row['filename'] == filename:
                row['edited'] = False  # Boolean statt 'False'
                row['manual_check_needed'] = False  # Boolean statt 'None'
                print(f"Reset {filename} to unedited status")
                break
        self._save_data()

#function to calculate arithmetic mean for resizing. 
def calc_arithmetic_mean(image, labeldirs=None):
    """
    computes the arithmetic mean of the yolo-label directories "labeldirs" for the given image. 
    
    input: 
      image, <string>: Path to the image file.
      labeldirs, <list of strings>: List of directories containing YOLO label files.
    return:
      mean_center, <tuple of floats>: (mean_x, mean_y) None if not found else the artihmetic mean in pixel coordinates.
      max_distance, <float>: Maximum distance from the mean center to the furthest annotation in pixels.
    """
    
    #input checking 
    if labeldirs is None:
        raise ValueError("labeldirs cannot be None")

    if not isinstance(labeldirs, list):
        raise ValueError("labeldirs must be a list of paths as strings")

    for label_dir in labeldirs:
        if not isinstance(label_dir, str):
            raise ValueError("labeldirs must be a list of paths as strings")

    if isinstance(labeldirs, str):
        labeldirs = [labeldirs]

    # load image 
    img = cv2.imread(image)
    if img is None:
        raise FileNotFoundError(f"Image not readable: {image}")
    img_h, img_w = img.shape[:2]

    # read labels and convert to pixel coordinates
    centers = []
    for label_dir in labeldirs:
        if not label_dir:
            continue
        label_file = os.path.join(label_dir, os.path.basename(image).replace('.jpg', '.txt'))
        if not os.path.exists(label_file):
            print(f"Label file {label_file} does not exist.")
            continue
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    try:
                        # parts: class_id, x_center_norm, y_center_norm, w_norm, h_norm
                        _, x_c, y_c, _, _ = parts[:5]
                        x_pix = float(x_c) * img_w
                        y_pix = float(y_c) * img_h
                        centers.append((x_pix, y_pix))
                    except ValueError:
                        # ungültige Zeile überspringen
                        continue

    if len(centers) == 0:
        raise FileNotFoundError("Your file is readable but contains no valid labels.")

    arr = np.array(centers, dtype=float)
    mean_xy = arr.mean(axis=0)
    arithmetic_mean = (float(mean_xy[0]), float(mean_xy[1]))

    distances = np.linalg.norm(arr - mean_xy, axis=1)
    max_distance = float(np.max(distances))
    return tuple(mean_xy), max_distance