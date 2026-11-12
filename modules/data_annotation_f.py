# Vinzent Aschir
# 27/09/2025

# this script contains the functions implementations that were needed to create the interactive Annotation pipeline.
import os
import csv
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
import shutil
from pathlib import Path
import random
import warnings
from typing import Dict, Tuple
plt.ion()



# note that visualisaiton (vis_picture) is from tools.py
# and apply center zoom and transform_coordinates are also from tools.py
# and is used in the pipeline, but the function is not defined here.

## ---- Functions of the Annotation pipeline ----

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

# function to transmit correct precitions to the manual annotation:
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
    from tools import apply_center_zoom, transform_coordinates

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

## -- Editing Table ----

#editing table class:
class EditingTable:
    def __init__(self, dir, csv_filename='editing_table.csv', csv_dir=None, filtern=False):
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

                # Handle anno_baby column (backward compatibility)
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
                'anno_baby': False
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

## ---- Rotation ----

def _print_progress_bar(current, total, prefix="Progress", bar_length=30):
    """Simple terminal progress bar without external dependencies."""
    if total <= 0:
        return

    ratio = current / total
    filled = int(bar_length * ratio)
    bar = "#" * filled + "-" * (bar_length - filled)
    end_char = "\n" if current >= total else "\r"
    print(f"{prefix}: [{bar}] {current}/{total}", end=end_char)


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
    from tools import rotate_coord

    os.makedirs(output_labels_path, exist_ok=True)
    if output_img_path is not None and not os.path.exists(output_img_path):
        os.makedirs(output_img_path, exist_ok=True)

    imgs_written = 0
    labels_written = 0
    processed = 0
    skipped_missing_img = 0

    label_files = [f for f in os.listdir(input_labels_path) if f.endswith('.txt')]
    total_files = len(label_files)
    if total_files == 0:
        print("No label files found for rotation.")
        return

    for idx, label_filename in enumerate(label_files, start=1):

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
        _print_progress_bar(idx, total_files, prefix="Rotate")

    print(f"Rotation complete: {processed} base files processed.")
    print(f"Written: {imgs_written} images, {labels_written} label files.")
    if skipped_missing_img:
        print(f"Skipped due to missing images: {skipped_missing_img}")
    print(f"Images saved to: {output_img_path}")
    print(f"Labels saved to: {output_labels_path}")


def copy_original_img_labels(input_img_path=None, input_labels_path=None, output_img_path=None, output_labels_path=None):
    """
    Copy only the original image/label pairs and skip rotated variants.

    Files with the suffixes _90, _180, or _270 before the extension are treated as rotations
    and are not copied.

    inputs:
    -----------
    input_img_path, <str>: Directory with source images. Optional when copying only labels.
    input_labels_path, <str>: Directory with source label files. Optional when copying only images.
    output_img_path, <str>: Directory for copied original images. Required when input_img_path is given.
    output_labels_path, <str>: Directory for copied original labels. Required when input_labels_path is given.

    returns: None
    """

    import shutil

    if input_img_path is None and input_labels_path is None:
        raise ValueError("Provide at least one input directory: input_img_path or input_labels_path")

    if input_img_path is not None and output_img_path is None:
        raise ValueError("output_img_path must be provided when input_img_path is used")
    if input_labels_path is not None and output_labels_path is None:
        raise ValueError("output_labels_path must be provided when input_labels_path is used")

    if output_img_path is not None:
        os.makedirs(output_img_path, exist_ok=True)
    if output_labels_path is not None:
        os.makedirs(output_labels_path, exist_ok=True)

    rotation_suffixes = ("_90", "_180", "_270")
    image_extensions = (".jpg", ".jpeg", ".png")
    copied_images = 0
    copied_labels = 0
    skipped_rotations = 0
    missing_images = 0

    if input_labels_path is not None:
        label_files = [f for f in os.listdir(input_labels_path) if f.endswith(".txt")]
        total_files = len(label_files)

        for idx, label_filename in enumerate(label_files, start=1):

            base_name = label_filename[:-4]
            if base_name.endswith(rotation_suffixes):
                skipped_rotations += 1
                _print_progress_bar(idx, total_files, prefix="Copy originals")
                continue

            if input_img_path is not None:
                source_image_file = None
                for extension in image_extensions:
                    candidate = os.path.join(input_img_path, f"{base_name}{extension}")
                    if os.path.exists(candidate):
                        source_image_file = candidate
                        break

                if source_image_file is None:
                    print(f"Warning: Image not found for original label {base_name}")
                    missing_images += 1
                    _print_progress_bar(idx, total_files, prefix="Copy originals")
                    continue

            source_label_file = os.path.join(input_labels_path, label_filename)
            target_label_file = os.path.join(output_labels_path, label_filename)
            shutil.copy2(source_label_file, target_label_file)
            copied_labels += 1

            if input_img_path is not None:
                target_image_file = os.path.join(output_img_path, os.path.basename(source_image_file))
                shutil.copy2(source_image_file, target_image_file)
                copied_images += 1

            _print_progress_bar(idx, total_files, prefix="Copy originals")

    elif input_img_path is not None:
        image_files = [f for f in os.listdir(input_img_path) if f.lower().endswith(image_extensions)]
        total_files = len(image_files)

        for idx, image_filename in enumerate(image_files, start=1):

            base_name, extension = os.path.splitext(image_filename)
            if base_name.endswith(rotation_suffixes):
                skipped_rotations += 1
                _print_progress_bar(idx, total_files, prefix="Copy originals")
                continue

            source_image_file = os.path.join(input_img_path, image_filename)
            target_image_file = os.path.join(output_img_path, image_filename)
            shutil.copy2(source_image_file, target_image_file)
            copied_images += 1
            _print_progress_bar(idx, total_files, prefix="Copy originals")

    print(f"Original copy complete: {copied_images} images and {copied_labels} labels copied.")
    if skipped_rotations:
        print(f"Skipped rotated label files: {skipped_rotations}")
    if missing_images:
        print(f"Missing original images: {missing_images}")
    print(f"Images saved to: {output_img_path}")
    print(f"Labels saved to: {output_labels_path}")

## ---- Resizing ----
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

# function that loads the picture, use the calculated arithmetic mean to center the image and cuts
# if possible an area around the mean with the size of the maximum distance to the furthest annotation + margin.
# The labels are recalculated and saved in a new directory.
def reframe_arithmetic_mean(image, labeldirs=None, margin=50, output_dir=None, show=False, save_cropped_image=True):
    """
    Reframe image and labels in all the directory mentioned in labeldirs based on arithmetic mean of
    all label points and store than in  a new directory output_dir must be specified.

    input:
    image, <str>: Path to the image file.
    labeldirs, <list of stings>: List of directories containing strings being the directories with the labels.
    margin, <int>: Margin from image border to furthest annotation.
    output_dir, <str>: Directory where reframed images and labels will be saved.
    show, <bool>: show and visualize.
    save_cropped_image, <bool>: If False, only save recalculated labels directly in output_dir.
    Returns:
    amount of images with two classes, <bool>: True if at least one image had two classes, else False.
    """

    if output_dir is None:
        raise ValueError("output_dir must be specified.")
    if labeldirs is None or len(labeldirs) == 0:
        raise ValueError("labeldirs must contain at least one directory.")
    if not save_cropped_image and len(labeldirs) > 1:
        raise ValueError("When save_cropped_image=False, pass exactly one label directory.")

    ## Image cropping ##
    # Calculate arithmetic mean and max distance
    arithmetic_mean, max_distance = calc_arithmetic_mean(image, labeldirs)
    mean_x, mean_y = arithmetic_mean

    if show:
        print(f"the recommended margin range is from {int(max_distance/4)} to {int(max_distance/2)} pixels.")

    # Load image
    if image is None:
        raise FileNotFoundError(f"Image not readable: {image}")
    img = cv2.imread(image)
    img_h, img_w = img.shape[:2]

    # Define cropping coordinates img
    x1 = int(max(mean_x - max_distance - margin, 0))
    y1 = int(max(mean_y - max_distance - margin, 0))
    x2 = int(min(mean_x + max_distance + margin, img_w))
    y2 = int(min(mean_y + max_distance + margin, img_h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Calculated crop is empty. Increase margin or check labels/image.")

    # Crop image
    cropped_img = img[y1:y2, x1:x2]

    # Save cropped image only when requested
    if save_cropped_image:
        os.makedirs(f"{output_dir}/images", exist_ok=True)
        output_image_path = f"{output_dir}/images/{os.path.basename(image)}"

        if not cv2.imwrite(output_image_path, cropped_img):
            raise IOError(f"Could not write image to {output_image_path}")

    ### label recalculation ###

    two_class = False
    for label_dir in labeldirs:
        # check input labels:
        if not label_dir:
            print(f"No label-directory exists called: {label_dir}.")
            continue
        label_file = os.path.join(label_dir, os.path.basename(image).replace('.jpg', '.txt'))
        if not os.path.exists(label_file):
            print(f"Label file {label_file} does not exist.")
            continue

        # label output
        if save_cropped_image:
            os.makedirs(f"{output_dir}/{os.path.basename(label_dir)}", exist_ok=True)
            if show:
                print(f"directory {output_dir}/{os.path.basename(label_dir)} was created.")
            output_label_file = os.path.join(f"{output_dir}/{os.path.basename(label_dir)}", os.path.basename(label_file))
        else:
            os.makedirs(output_dir, exist_ok=True)
            output_label_file = os.path.join(output_dir, os.path.basename(label_file))

        with open(label_file, 'r') as f_in, open(output_label_file, 'w') as f_out:
            for line in f_in:
                parts = line.strip().split()
                if len(parts) >= 5:
                    try:
                        class_id, x_c, y_c, w_n, h_n = parts[:5]

                        if class_id != '0' and two_class==False:
                            two_class=True

                        x_pix = float(x_c) * img_w
                        y_pix = float(y_c) * img_h

                     # Adjust coordinates
                        x_pix_new = x_pix - x1
                        y_pix_new = y_pix - y1
                        new_width = (x2 - x1)
                        new_height = (y2 - y1)

                    # Convert back to normalized coordinates (relative to new crop)
                        new_w_n = (float(w_n) * img_w) / new_width
                        new_h_n = (float(h_n) * img_h) / new_height
                        new_x_c = x_pix_new / new_width
                        new_y_c = y_pix_new / new_height

                    # clamp values to [0,1]
                        new_x_c = max(0.0, min(1.0, new_x_c))
                        new_y_c = max(0.0, min(1.0, new_y_c))
                        new_w_n = max(0.0, min(1.0, new_w_n))
                        new_h_n = max(0.0, min(1.0, new_h_n))

                        f_out.write(f"{class_id} {new_x_c:.6f} {new_y_c:.6f} {new_w_n:.6f} {new_h_n:.6f}\n")
                    except ValueError:
                        continue

    if show and save_cropped_image:
        from tools import vis_picture
        vis_picture(filename=os.path.basename(image),
                    image_path=f"{output_dir}/images",
                    label_path=f"{output_dir}/{os.path.basename(labeldirs[0])}",
                    bounding_box=False,
                    show=True)
    return two_class

## ---- Annotation Overview ----

# function that counts in a dir of labels how many filopodia tips are annotated of each class:
def count_classes_appearing(label_dir, use_class_names=True):
    """<details>
    <summary>Count YOLO point labels per class in a label directory.</summary>

    Inputs:
      - label_dir: directory containing YOLO .txt label files.
      - use_class_names: when True, replace class ids with names from
        ../classes.names where available.
    Purpose:
      Summarize which classes appear in annotation files and how many points are
      annotated for each class.
    Method:
      Read all .txt files, accept rows with at least five YOLO columns, parse the
      class id, ignore malformed rows, and optionally map class ids to names.
    Printed output:
      - none
    Return value:
      - dictionary mapping class name or class id to point count.
    Previous names:
      - data_annotation_f.count_points_per_class
      - breakdown2_yolo.count_classes_appearing
    </details>"""
    from collections import Counter

    class_counts = Counter()

    for filename in os.listdir(label_dir):
        if not filename.endswith(".txt"):
            continue

        with open(os.path.join(label_dir, filename), "r") as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    class_id = int(float(parts[0]))
                    [float(value) for value in parts[1:5]]
                except ValueError:
                    continue
                class_counts[class_id] += 1

    class_names = {}
    class_names_path = os.path.join(label_dir, "..", "classes.names")
    if use_class_names and os.path.exists(class_names_path):
        with open(class_names_path, "r") as file:
            for idx, line in enumerate(file):
                class_names[idx] = line.strip()

    result = {}
    for class_id, count in sorted(class_counts.items()):
        result[class_names.get(class_id, class_id)] = count

    return result


# Inputs: label_dir.
# Purpose: Infer class count metadata from YOLO labels in one label directory.
# Printing: does not print.
# Output: returns (class_count, classes_appearing, class_counts).
def infer_class_parameters(label_dir):
    class_counts = count_classes_appearing(label_dir, use_class_names=False)
    class_ids = sorted(int(class_id) for class_id in class_counts)
    if not class_ids:
        raise ValueError(f"no class labels found in {label_dir}")

    class_count = max(class_ids) + 1
    classes_appearing = len(class_ids)
    return class_count, classes_appearing, class_counts

# function to change all class 1 to class 0 in one label dir (for testing the one class evaluation):
def convert_to_one_class(label_dir, output_dir):
    import os

    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(label_dir):
        if filename.endswith(".txt"):
            with open(os.path.join(label_dir, filename), "r") as f:
                lines = f.readlines()

            with open(os.path.join(output_dir, filename), "w") as f_out:
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        parts[0] = "0"  # set class to 0
                        f_out.write(" ".join(parts) + "\n")

# mix up cropped rotations with uncropped ones.
def build_balanced_mixed_dataset(
    origin_a: str,
    origin_b: str,
    seed: int = 42,
    output_dir: str = "./data/custom_rot_mix_50_50",
):
    """
    Build one mixed dataset with 50/50 contribution from origin_a and origin_b.

    Hardcoded directory layout in each origin:
      - images
      - one_class_labels
      - two_class_labels

    output_dir controls both where and how the output folder is named, e.g.:
      ./data/custom_rot_mix_50_50
      ./data/my_new_mix
      /absolute/path/to/mix_dir

    Duplicate image names across both origins are removed by assigning each shared
    filename to exactly one origin (randomly, seed-controlled), so final output
    has unique image names.

    Images with missing one_class or two_class labels are skipped (with warnings).
    """

    images_subdir = "images"
    one_class_subdir = "one_class_labels"
    two_class_subdir = "two_class_labels"
    output_dir = Path(output_dir)
    allowed_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    rng = random.Random(seed)

    origin_a = Path(origin_a)
    origin_b = Path(origin_b)

    a_img_dir = origin_a / images_subdir
    b_img_dir = origin_b / images_subdir
    a_one_dir = origin_a / one_class_subdir
    b_one_dir = origin_b / one_class_subdir
    a_two_dir = origin_a / two_class_subdir
    b_two_dir = origin_b / two_class_subdir

    for p in [a_img_dir, b_img_dir, a_one_dir, b_one_dir, a_two_dir, b_two_dir]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required directory: {p}")

    out_img_dir = output_dir / images_subdir
    out_one_dir = output_dir / one_class_subdir
    out_two_dir = output_dir / two_class_subdir

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_one_dir.mkdir(parents=True, exist_ok=True)
    out_two_dir.mkdir(parents=True, exist_ok=True)

    def collect_images(img_dir: Path) -> Dict[str, Path]:
        mapping = {}
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in allowed_exts:
                mapping.setdefault(p.name, p)
        return mapping

    a_images = collect_images(a_img_dir)
    b_images = collect_images(b_img_dir)

    names_a = set(a_images.keys())
    names_b = set(b_images.keys())

    shared = sorted(names_a & names_b)
    only_a = set(names_a - names_b)
    only_b = set(names_b - names_a)

    shared_shuffled = shared[:]
    rng.shuffle(shared_shuffled)
    half = len(shared_shuffled) // 2
    assigned_to_a = set(shared_shuffled[:half])
    assigned_to_b = set(shared_shuffled[half:])

    candidates_a = sorted(list(only_a | assigned_to_a))
    candidates_b = sorted(list(only_b | assigned_to_b))

    if len(candidates_a) == 0 or len(candidates_b) == 0:
        raise ValueError(
            f"Cannot build 50/50 mix. Available candidates -> A: {len(candidates_a)}, B: {len(candidates_b)}"
        )

    def filter_labeled_candidates(candidates, one_dir: Path, two_dir: Path, origin_name: str):
        eligible = []
        missing_one = 0
        missing_two = 0

        for filename in candidates:
            stem = Path(filename).stem
            one_path = one_dir / f"{stem}.txt"
            two_path = two_dir / f"{stem}.txt"

            has_one = one_path.exists()
            has_two = two_path.exists()

            if has_one and has_two:
                eligible.append(filename)
            else:
                if not has_one:
                    missing_one += 1
                    warnings.warn(
                        f"Skipping {filename} from {origin_name}: missing one_class label ({one_path})"
                    )
                if not has_two:
                    missing_two += 1
                    warnings.warn(
                        f"Skipping {filename} from {origin_name}: missing two_class label ({two_path})"
                    )

        return eligible, missing_one, missing_two

    eligible_a, missing_one_a, missing_two_a = filter_labeled_candidates(
        candidates_a, a_one_dir, a_two_dir, "origin_a"
    )
    eligible_b, missing_one_b, missing_two_b = filter_labeled_candidates(
        candidates_b, b_one_dir, b_two_dir, "origin_b"
    )

    if len(eligible_a) == 0 or len(eligible_b) == 0:
        raise ValueError(
            f"No eligible labeled images remain after filtering. A={len(eligible_a)}, B={len(eligible_b)}"
        )

    max_balanced_total = 2 * min(len(eligible_a), len(eligible_b))
    per_origin = max_balanced_total // 2

    chosen_a = rng.sample(eligible_a, per_origin)
    chosen_b = rng.sample(eligible_b, per_origin)

    def copy_item(filename: str, src_img_map: Dict[str, Path], src_one_dir: Path, src_two_dir: Path):
        src_img = src_img_map[filename]
        shutil.copy2(src_img, out_img_dir / filename)

        stem = Path(filename).stem
        src_one = src_one_dir / f"{stem}.txt"
        src_two = src_two_dir / f"{stem}.txt"

        shutil.copy2(src_one, out_one_dir / src_one.name)
        shutil.copy2(src_two, out_two_dir / src_two.name)

    # Summary print for the user
    print("Building balanced mixed dataset:")
    print(f"  origin_a: {origin_a} ({len(candidates_a)} candidates after assignment)")
    print(f"  origin_b: {origin_b} ({len(candidates_b)} candidates after assignment)")
    print(f"  Selected images per side: {per_origin}")
    print(f"  Total images to copy: {max_balanced_total}")

    total_to_copy = len(chosen_a) + len(chosen_b)
    current_copy = 0

    for fname in chosen_a:
        copy_item(fname, a_images, a_one_dir, a_two_dir)
        current_copy += 1
        _print_progress_bar(current_copy, total_to_copy, prefix="Copying balanced mix")

    for fname in chosen_b:
        copy_item(fname, b_images, b_one_dir, b_two_dir)
        current_copy += 1
        _print_progress_bar(current_copy, total_to_copy, prefix="Copying balanced mix")

    print("\nDone.")
    print(f"Output directory: {output_dir}")
    print(f"Images copied: {max_balanced_total} (A={per_origin}, B={per_origin})")
    print(f"Candidates after dedupe (before label filter): A={len(candidates_a)}, B={len(candidates_b)}")
    print(f"Eligible labeled candidates: A={len(eligible_a)}, B={len(eligible_b)}")
    print(f"Shared names between origins: {len(shared)}")
    print(f"Max balanced total possible: {max_balanced_total}")
    print(f"Skipped due to missing one_class labels: {missing_one_a + missing_one_b}")
    print(f"Skipped due to missing two_class labels: {missing_two_a + missing_two_b}")
