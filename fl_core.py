# core routines used for line finding
import sys

import numpy as np
import math
import cv2

# return height, width, channels = img.shape
def get_image_info(image):
    return image.shape

def rotate_point(point, center, angle_rad):
    # Rotate a point around a center by a given angle in radians.
    # Angle is in radians, negative is counter-clockwise
    # Returns the new coordinates of the point after rotation.
    x, y = point
    cx, cy = center
    cos_a = np.cos(-angle_rad)
    sin_a = np.sin(-angle_rad)
    new_x = cos_a * (x - cx) - sin_a * (y - cy) + cx
    new_y = sin_a * (x - cx) + cos_a * (y - cy) + cy
    return (new_x, new_y)

def rotate_and_transform_point(point, center, angle_rad, inverse_transform_fn):
    pt_rot = rotate_point(point, center, angle_rad)
    pt_transform = inverse_transform_fn(map(int,pt_rot))
    return pt_transform

def rotate_line(line, center, angle_rad):
    # Rotate a line (defined by two points) around a center by a given angle in radians.
    # Returns the new coordinates of the line after rotation.
    (x1, y1), (x2, y2) = line
    new_start = rotate_point((x1, y1), center, angle_rad)
    new_end = rotate_point((x2, y2), center, angle_rad)
    return (new_start, new_end)

def rotate_image(image, angle_rad):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, np.degrees(angle_rad), 1.0)
    return cv2.warpAffine(image, rotation_matrix, (width, height))

# Rotate a list of (x,y) points.
# Specify the pivot point and the angle (degrees)
def rotate_list_of_points(points, angle_deg, pivot=(0.0, 0.0)):
    # Convert inputs to NumPy arrays
    pts = np.asarray(points, dtype=float)
    pivot = np.asarray(pivot, dtype=float)

    # Convert angle to radians and build the 2x2 rotation matrix
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])

    # Shift to origin, rotate, and shift back
    # Note: pts @ R.T handles an (N, 2) array of row vectors
    rotated_pts = (pts - pivot) @ R.T + pivot

    # return rotated points as list of integers
    rotated_pts = rotated_pts.astype(int)
    return rotated_pts.tolist()

# Given a list of points, translate the points so that the x,y values 
# have the smallest possible values and then add offset to x and y
def translate_points(points, offset = 0):
    pts = np.asarray(points, dtype=int)
    min_x = pts[:,0].min()
    min_y = pts[:,1].min()
    return (pts - [min_x, min_y] + offset).tolist()



def get_distance_between_2_points(pt1, pt2):
    return math.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)

# shortest distance from point p1 to the infinite line segment defined by points p2 and p3
def point_to_infinite_line_distance(p1, p2, p3):
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3
    
    # Line equation coefficients: Ax + By + C = 0
    A = y3 - y2 ; B = x2 - x3; C = x3 * y2 - y3 * x2
    
    # Perpendicular distance formula
    numerator = abs(A * x1 + B * y1 + C)
    denominator = math.sqrt(A**2 + B**2)
    
    return numerator / denominator

def points_are_close(pt1, pt2, thresh=10):
    return get_distance_between_2_points(pt1, pt2) < thresh

# compute angular tolerance based on line length, and use it to check if the angle of a new point 
# is consistent with the average angle of the line so far.
def get_angle_tol(line_length):
    return abs(np.arctan2(1.9, line_length)) if line_length > 0 else np.pi/2
    
def get_side_of_tab(start_pt, end_pt, tl_bbox, br_bbox):
    """ Determine which side of the bounding box a tab neck is on. """
    cx = (tl_bbox[0] + br_bbox[0]) / 2
    cy = (tl_bbox[1] + br_bbox[1]) / 2
    diff_x = abs(start_pt[0] - end_pt[0])
    diff_y = abs(start_pt[1] - end_pt[1])
    min_from_bb_x = 0.1 * abs(br_bbox[0] - tl_bbox[0])
    min_from_bb_y = 0.1 * abs(br_bbox[1] - tl_bbox[1])
    # print(f"SIDE: {start_pt} -> {end_pt} : diffx = {diff_x}   diffy= {diff_y}  min_from_bbx = {min_from_bb_x:.1f} min_from_bby={min_from_bb_y:.1f} ", end='')
    # print(f"tl={tl_bbox} br={br_bbox}")

    if diff_x > diff_y: # top or bottom
        if start_pt[1] < cy and end_pt[1] < cy:
            if abs(min(start_pt[1], end_pt[1]) - tl_bbox[1]) < min_from_bb_y: return "" # neck of tab/blank is too close to bbox
            return 'T'  # Top
        elif start_pt[1] > cy and end_pt[1] > cy:
            if abs(min(start_pt[1], end_pt[1]) - br_bbox[1]) < min_from_bb_y: return "" # neck of tab/blank is too close to bbox
            return 'B'  # Bottom
        else:
            #print(f"\nfl_core: get_side: ERROR: Cannot determine bbox top or bottom side for line segment from {start_pt} to {end_pt}.\n") # left or right
            #k = cv2.waitKey(0)
            pass
    else: # left or right
        if start_pt[0] < cx and end_pt[0] < cx:
            if abs(min(start_pt[0], end_pt[0]) - tl_bbox[0]) < min_from_bb_x: return "" # neck of tab/blank is too close to bbox
            return 'L'  # Left
        elif start_pt[0] > cx and end_pt[0] > cx:
            if abs(min(start_pt[0], end_pt[0]) - br_bbox[0]) < min_from_bb_x: return "" # neck of tab/blank is too close to bbox
            return 'R'  # Right
        else:
            #print(f"\nfl_core: get_side: ERROR: Cannot determine bbox left or right side for line segment from {start_pt} to {end_pt}.\n") # top or bottom
            #k = cv2.waitKey(0)
            pass
    return ""

def get_side_of_blank(start_pt, end_pt, tl_bbox, br_bbox):
    """ Determine which side of the bounding box a blank neck is on. """
    cx = (tl_bbox[0] + br_bbox[0]) / 2
    cy = (tl_bbox[1] + br_bbox[1]) / 2
    diff_x = abs(start_pt[0] - end_pt[0])
    diff_y = abs(start_pt[1] - end_pt[1])
    max_from_bb_x = 0.2 * abs(br_bbox[0] - tl_bbox[0])
    max_from_bb_y = 0.2 * abs(br_bbox[1] - tl_bbox[1])
    #print(f"SIDE: {start_pt} -> {end_pt} : diffx = {diff_x}   diffy= {diff_y}  max_from_bbx = {max_from_bb_x:.1f} max_from_bby={max_from_bb_y:.1f} ", end='')
    #print(f"tl={tl_bbox} br={br_bbox}")
    if diff_x > diff_y: # top or bottom
        # both x cords must be away from left/right edge
        for x in [start_pt[0], end_pt[0]]:
            if abs(x-tl_bbox[0]) < max_from_bb_x or abs(x-br_bbox[0]) < max_from_bb_x:
                return ""
        if start_pt[1] < cy and end_pt[1] < cy:
            if abs(min(start_pt[1], end_pt[1]) - tl_bbox[1]) > max_from_bb_y: return "" # neck of tab/blank is too far from bbox
            return 'T'  # Top
        elif start_pt[1] > cy and end_pt[1] > cy:
            if abs(min(start_pt[1], end_pt[1]) - br_bbox[1]) > max_from_bb_y: return "" # neck of tab/blank is too far from bbox
            return 'B'  # Bottom
        else:
            #print(f"\nfl_core: get_side: ERROR: Cannot determine bbox top or bottom side for line segment from {start_pt} to {end_pt}.\n") # left or right
            #k = cv2.waitKey(0)
            pass
    else: # left or right
        # both y coords must be away from top/bottom edge
        for y in [start_pt[1], end_pt[1]]:
            if abs(y-tl_bbox[1]) < max_from_bb_y or abs(y-br_bbox[1]) < max_from_bb_y:
                return ""
        if start_pt[0] < cx and end_pt[0] < cx:
            if abs(min(start_pt[0], end_pt[0]) - tl_bbox[0]) > max_from_bb_x: return "" # neck of tab/blank is too far from bbox
            return 'L'  # Left
        elif start_pt[0] > cx and end_pt[0] > cx:
            if abs(min(start_pt[0], end_pt[0]) - br_bbox[0]) > max_from_bb_x: return "" # neck of tab/blank is too far from bbox
            return 'R'  # Right
        else:
            #print(f"\nfl_core: get_side: ERROR: Cannot determine bbox left or right side for line segment from {start_pt} to {end_pt}.\n") # top or bottom
            #k = cv2.waitKey(0)
            pass
    return ""

# Calculate angle in radians between the line from start_point to pt and the horizontal axis.
# Always returns a positive angle between 0 and 2*pi.
def get_angle(pt, start_point):
    a = np.arctan2(pt[1] - start_point[1], pt[0] - start_point[0])
    while a < 0.0:
        a += 2*np.pi
    return a

# Calculate the smallest difference between two angles in radians, accounting for wraparound at 2*pi.
def get_angle_diff(angle1, angle2):
    diff = abs(angle1 - angle2)
    if diff > np.pi:
        diff = abs(2*np.pi - diff)
    return diff

# Get angle between 2 lines defined by end points:
# Line1: p1-p2  Line2: pt2-pt3
def get_angle_between_3_points(pt1, pt2, pt3):
    a1 = get_angle(pt2, pt1)
    a2 = get_angle(pt2,pt3)
    return get_angle_diff(a1,a2)


# Get the bounding box from a list of lines. The bounding box is defined by the top-left and bottom-right corners.
# the argument lines is a list of (start_pt, end_pt) where each point is (x,y)
# Returns two values tl_pt and br_pt which are both (x,y) points
def get_bounding_box_from_lines(lines):
    if not lines:
        return None, None

    min_x = min(min(line[0][0], line[1][0]) for line in lines)
    max_x = max(max(line[0][0], line[1][0]) for line in lines)
    min_y = min(min(line[0][1], line[1][1]) for line in lines)
    max_y = max(max(line[0][1], line[1][1]) for line in lines)

    return (min_x, min_y), (max_x, max_y)


def get_bbox_from_points(points):
    """
    Given a list of points, return the bounding box that contains all the points.
    The bounding box is defined by the top-left and bottom-right corners."""
    if not points:
        return None, None

    min_x = min(pt[0] for pt in points)
    max_x = max(pt[0] for pt in points)
    min_y = min(pt[1] for pt in points)
    max_y = max(pt[1] for pt in points)

    return (min_x, min_y), (max_x, max_y)


def find_piece_center(img):
    # Find the coordinates of all white pixels
    white_pixels = np.argwhere(img == 255)
    
    # Calculate the center of mass
    center_x = np.mean(white_pixels[:, 1])
    center_y = np.mean(white_pixels[:, 0])
    
    return int(center_x), int(center_y)

def find_initial_start_point(gray):
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            if gray[y, x] >= 127:
                return (x, y)
    return None

# Search an ever-expanding circle around the last point, looking for a set pixel.
def find_local_start_point(gray, last_point, size_thresh=100, color_thresh=255):
    # print(f"Searching for local start point around {last_point} with size_thresh {size_thresh} and color_thresh {color_thresh}.")
    x, y = last_point
    for dist in range(1, size_thresh + 1):
        for new_y in range(y - dist, y + dist + 1):
            if new_y in [y - dist, y + dist]:
                for new_x in range(x-dist, x+dist+1):
                    if 0 <= new_x < gray.shape[1] and 0 <= new_y < gray.shape[0]:
                        if gray[new_y, new_x] >= color_thresh:
                            return (new_x, new_y)
            else:
                for new_x in [x - dist, x + dist]:
                    if 0 <= new_x < gray.shape[1] and 0 <= new_y < gray.shape[0]:
                        if gray[new_y, new_x] >= color_thresh:
                            return (new_x, new_y)

    return None


# Helper function
# Calculate all the pixel positions that form the edge of a box centered 
# at pointXY with edge length box_len, and that lie within a bounding box
# 0 <= x < maxX, 0 <= y < maxY
def get_box_pixel_list(pointXY, box_len, maxX, maxY):
    assert box_len % 2 == 1, "Box length must be odd"  # 1,3,5,7...
    half_len = box_len // 2
    x_min = pointXY[0] - half_len
    x_max = pointXY[0] + half_len 
    y_min = pointXY[1] - half_len
    y_max = pointXY[1] + half_len
    pixels = []
    if y_min >= 0:
        for x in range(x_min, x_max + 1):
            if x >=0 and x < maxX:  pixels.append((x, y_min))
    if y_max < maxY:
        for x in range(x_min, x_max + 1):
            if x >=0 and x < maxX:  pixels.append((x, y_max))
    if x_min >= 0:
        for y in range(y_min + 1, y_max):
            if y >= 0 and y < maxY:  pixels.append((x_min, y))
    if x_max < maxX:
        for y in range(y_min + 1, y_max):
            if y >= 0 and y < maxY:  pixels.append((x_max, y))
    # if box_len > 3:
    #     print(f"P ({pointXY[0]},{pointXY[1]}):")
    #     print(f"   Box len {box_len}: ",end='')
    #     for p in pixels: print(f"{p[0]},{p[1]} ", end='')
    #     print("")
    return pixels

# Given a point XY, search in expanding squares around pointXY until we find at least one
# pixel that is set and not in visited. If we hit max_box_len and nothing found then return None.
# If we find several all in the same box then return all
def find_nearest_pixels(pointXY, img, visited, max_box_len):
    for box_len in range(1, max_box_len, 2):
        pixels = get_box_pixel_list(pointXY, box_len, img.shape[1], img.shape[0])
        if len(pixels):
            candidates = [p for p in pixels if p not in visited and img[p[1], p[0]] >= 127]
            if candidates:
                return candidates

    # cv2.rectangle(img, (pointXY[0]-max_box_len//2, pointXY[1]-max_box_len//2), (pointXY[0]+max_box_len//2, pointXY[1]+max_box_len//2), (127,127,127), 1)        
    return None

# Given a point XY, search in expanding squares around pointXY until we find a
# pixel that is set and not in visited. If we hit max_box_len and nothing found then return None.
def find_nearest_pixel(pointXY, img, visited, max_box_len):
    candidates = find_nearest_pixels(pointXY, img, visited, max_box_len) # sorted by length, nearest first
    if candidates: return candidates[0] 
    return None

# return the list of locations of all pixels in the image that are set (i.e. have a value greater than 127)
# only explore within a square radius of max_box_len around the startXY point.
def get_adjacent_points(gray, point, radius=1,thresh=127):
    x, y = point
    adjacent_points = []
    for dy in range(-radius, 1+radius):
        for dx in range(-radius, 1+radius):
            if dx == 0 and dy == 0:
                continue
            new_x = x + dx
            new_y = y + dy
            if new_x >= 0 and new_x < gray.shape[1] and new_y >= 0 and new_y < gray.shape[0]:
                #print(f"Checking adjacent point ({new_x}, {new_y}) with value {gray[new_y][new_x]} against threshold {thresh}.")
                if gray[new_y][new_x] >= thresh:
                    adjacent_points.append((new_x, new_y))
                    # print(f"Added adjacent point ({new_x}, {new_y}) to list.")
    return adjacent_points

# Given an image that contains a single curve defined by non-zero pixel values, 
# and a starting point (startXY) on the curve,
# return a list that contains all the points on the curve until you return to the 
# original startpoint or there are no more pixels set.
def get_curve_points(img_grey, startXY):
    if img_grey[startXY[1], startXY[0]] == 0:
        raise ValueError(f"Starting point {startXY} is not on the curve (pixel value is 0).")

    curve_points = [startXY]
    visited = set(curve_points)
    current_point = startXY

    while True:
        next_points = find_nearest_pixels(current_point, img_grey, visited, max_box_len=20)
        if next_points is None:
            # print(f"At {current_point} and cannot find any more set pixels.")
            return curve_points
        curve_points.extend(next_points)
        for next_point in next_points: visited.add(next_point)
        current_point = next_points[0]


# Returns 6 color palette and names. Colors are (B:G:R) tuples.
def get_palette(palette_size=6):
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    names = ["Blue", "Green", "Red", "Cyan", "Magenta", "Yellow"]
    return (palette[:palette_size], names[:palette_size])

def draw_lines_on_color_image(image, lines, palette, dx=3, thickness=1):
    color_index = 0
    for line in lines:
        (x1, y1), (x2, y2) = line
        cv2.line(image, (int(x1+dx), int(y1)), (int(x2+dx), int(y2)), palette[color_index % len(palette)], thickness=thickness)
        color_index = (color_index + 1) % len(palette)

def draw_poly(image, pts, color=(0,0,255), thickness=4):
        for i,pt in enumerate(pts):
            next_pt = pts[(i+1)%(len(pts))]
            cv2.line(image, (int(pt[0]), int(pt[1])), (int(next_pt[0]),int(next_pt[1])), color, thickness=thickness)

def draw_triangle(image, pts3, color=(0, 255, 0), thickness=1):
    cv2.polylines(image, [np.array([[pts3[0][0], pts3[0][1]], [pts3[1][0], pts3[1][1]], [pts3[2][0], pts3[2][1]]], dtype=np.int32)], isClosed=True, color=color, thickness=thickness)   

# show an image and optionally wait for a keypress (in which case delete the image)
# scale or do not scale.
def show_image(img, str="Image", max_side=1000, scale= None,wait_for_key=True, interpolation=cv2.INTER_CUBIC):
    if scale is not None:
        scale_factor = scale
    else:
        x_scale_factor = max_side / img.shape[1]
        y_scale_factor = max_side / img.shape[0]
        scale_factor = min(x_scale_factor, y_scale_factor, 1.0)
    resized_image = cv2.resize(img, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=interpolation)
    cv2.imshow(str, resized_image)
    if wait_for_key:
        k = cv2.waitKey(0)
        if k == 27:  # ESC key
            cv2.destroyAllWindows()
            sys.exit(1)

def show_list_of_points(pts, text="Image",color=(0,0,255), max_side=1000, scale= None):
    min_x = min(x for x,_ in pts)
    min_y = min(y for _,y in pts)
    max_x = max(x for x,_ in pts)
    max_y = max(y for _,y in pts)
    img = np.zeros((max_y-min_y+10, max(200, max_x-min_x+10), 3), dtype=np.uint8)
    for x,y in pts:
        img[y-min_y+5,x-min_x+5] = color
    show_image(img, str=text, max_side = max_side, scale= scale, wait_for_key=True)

def print_histogram(values, bin_labels):
    scale = max(values)/60
    for i, v in enumerate(values):
        print(f"{bin_labels[i]} {int(values[i] / scale) * '#'}")

def convert_img_to_binary(image, thresh=127):
    if len(image.shape) == 2:
        gray = image
    elif len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unknown image shape dimension: {len(image.shape)}")

    return np.where(gray >= thresh, 255, 0).astype(np.uint8)

def convert_img_to_gray(image):
    if len(image.shape) == 2:
        return image.copy()
    elif len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Unknown image shape dimension: {len(image.shape)}")

def convert_img_to_bgr(image):
    if len(image.shape) == 3:
        return image.copy()
    elif len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError("Unknown image shape dimension: {len(image.shape)}")

def convert_img_to_bgra(image):
    if len(image.shape) == 4:
        return image.copy()
    elif len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    else:
        raise ValueError("Unknown image shape dimension: {len(image.shape)}")

def convert_ImgA_to_same_type_as_ImgB(imgA, imgB):
    if imgA.shape == imgB.shape:
        return imgA.copy()
    if len(imgB.shape) == 2:
        return convert_img_to_gray(imgA)
    if len(imgB.shape) == 3:
        return convert_img_to_bgr(imgA)
    if len(imgB.shape) == 4:
        return convert_img_to_bgra(imgA)
    raise ValueError("Unsupported image type combination")

# Given an image contining a curve, if the curve has any small (1 or 2 pixel) breaks then
# join them up so that the curver is contiguous from start to finish.
def make_curve_contiguous(img):
    # find a starting point somewhere on the curve
    x = img.shape[1]//2
    for y in range(0,img.shape[0]//2):
        if img[y, x] >= 127:
            start_point = (x, y)
            break
    else:
        raise ValueError("No starting point found on the curve.")
    # follow the curve from start to finish and join up any breaks that are found.
    curve_points = get_curve_points(img, start_point)
    # print(f"make_curve_contiguous: Found {len(curve_points)} points on the curve.")
    for i in range(len(curve_points)-1):
        pt1 = curve_points[i]
        pt2 = curve_points[i+1]
        if abs(pt1[0]-pt2[0])>1 or abs(pt1[1]-pt2[1]) > 1:
            cv2.line(img, pt1, pt2, 255, 1)
            # print(f"--- Joined break between points {pt1} and {pt2}.")

    curve_points = get_curve_points(img, start_point)

    # check again - should not see any breaks now.
    for i in range(len(curve_points)-1):
        pt1 = curve_points[i]
        pt2 = curve_points[i+1]
        if abs(pt1[0]-pt2[0])>1 or abs(pt1[1]-pt2[1]) > 1:
            # Ordering may be off so just check there is a pixel surrounding it
            nearp = find_nearest_pixel(pt2, img, (pt2), max_box_len=3)
            assert nearp is not None, f"make_curve_contiguous: Found a break at {pt2} that should have been joined."

    # We don't know if we have gone round clockwise or anti-clockwise so we will need to fix it
    # to make it always clockwise. If the average x value of the first 25% are on the left side 
    # of the average x value of the whole curve then we are going anti-clockwise and need to reverse the order.
    avg_x = sum(pt[0] for pt in curve_points[0:len(curve_points)//4]) / len(curve_points[0:len(curve_points)//4])
    # print(f"Start x was {start_point[0]}  avg_x of first 25% = {avg_x} ")
    if avg_x < sum(pt[0] for pt in curve_points) / len(curve_points):
        curve_points.reverse()
        # print(f"Reversed the order of the curve points to make it clockwise.")
    return curve_points

# Scale and place the foreground image onto the background image at the specified position and dimensions.
# If no scaling is needed then leave fgnd_dimensions as None. 
# The fgnd_position_2d is the top-left corner of where the foreground will be placed on the background.
def scale_and_place_foreground_with_background(foreground, background,fgnd_position_2d, fgnd_dimensions=None):
    # print(f"scale_and_place_foreground_with_background: fgnd_position_2d={fgnd_position_2d}, fgnd_dimensions={fgnd_dimensions}")
    bgnd_bgra = convert_img_to_bgra(background)
    fgnd_img = convert_img_to_bgra(foreground)

    # Scale the foreground if dimensions are provided
    if fgnd_dimensions is not None:
        fg_resized = cv2.resize(fgnd_img, fgnd_dimensions, interpolation=cv2.INTER_AREA)
    else:
        fg_resized = fgnd_img

    fg_h, fg_w = fg_resized.shape[:2]

    x_offset, y_offset = fgnd_position_2d

    # print(f"foreground w x h = {fg_w},{fg_h}.  BG pos = {x_offset},{y_offset}.")
    # Separate the BGR color channels and the Alpha channel
    fg_bgr = fg_resized[:, :, :3]
    alpha = fg_resized[:, :, 3] / 255.0  # Normalize alpha to range [0.0, 1.0]

    # Extract the Region of Interest (ROI) from the background
    roi = bgnd_bgra[y_offset : y_offset + fg_h, x_offset : x_offset + fg_w]

    # Blend each color channel using the alpha mask
    for c in range(3):
        roi[:, :, c] = (alpha * fg_bgr[:, :, c]) + ((1 - alpha) * roi[:, :, c])

    # Put the blended ROI back into the background
    bgnd_bgra[y_offset : y_offset + fg_h, x_offset : x_offset + fg_w] = roi

    cv2.imwrite("output_transparent.png", bgnd_bgra)
    return bgnd_bgra