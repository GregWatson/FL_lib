# Types used by Jigsaw solver
import cv2
import numpy as np
from enum import Enum
from math import sqrt
from fl_core import get_angle_between_3_points, scale_and_place_foreground_with_background, rotate_image
from fl_core import get_bbox_from_points

def line_len(pt1, pt2):
    return sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)


class PieceType(Enum):
    CORNER = 0
    EDGE = 1
    MIDDLE = 2

class SideType(Enum):
    EDGE = 0 # Edge of the puzzle
    TAB = 1 # Outward calibration
    BLANK = 2 # Inward calibration
    CURVE = 3 # Irregular but not a distinct tab or socket. Kind of "Other"

    def get_connecting_type(self):
        """ Return the side type that connects to the given side type. """
        if self == SideType.EDGE or self == SideType.CURVE:
            return None
        return SideType.TAB if self == SideType.BLANK else SideType.BLANK 

    def sideType_String(self):
        if self == SideType.EDGE: return "Edge"
        elif self == SideType.CURVE: return "Curve"
        elif self == SideType.TAB: return "Tab"
        else: return "Blank"


class P_Triangle:
    """ Info about a triangle on a side.
    NOTE: if there are 3 points then they are always ordered as corner1, corner2, mid-point
    """
    points: list [ tuple ] | None # Either 2 (edge) or 3 (Tab, blank) points
    lengths: list | None  # of sides. Side is opposite point in list order.
    angles: list [ float ] | None # angles associated with each point (radians)

    def __init__(self, points=None):
        self.points = points
        self.lengths = None
        self.angles = None
        if points != None:
            if len(points) == 2: # Edge
                self.lengths = [line_len(points[0], points[1])]
                self.angles = [0]
            elif len(points) == 3: # triangle
                self.lengths = [line_len(points[1], points[2]), # type: ignore
                                line_len(points[2], points[0]), # type: ignore
                                line_len(points[0], points[1]) ] # type: ignore
                self.angles = [ get_angle_between_3_points(points[1], points[0], points[2]), # corner 1
                                get_angle_between_3_points(points[0], points[1], points[2]), # corner 2
                                get_angle_between_3_points(points[0], points[2], points[1]) ] # mid-point / apex
            else:
                print(f"Error: Wrong number of points in edge endpoints - expected 2 (edge) or 3 (tab/blank). Got {len(points)}")
                exit(1)

# class P_Side:
#     """ Info about a single side of a piece """
#     side_type: SideType | None = None # Type
#     triangle: P_Triangle | None = None # Info about triangle on side

#     def __init__(self, side_type = None, triangle = None):
#         self.side_type = side_type
#         self.triangle = triangle

class P_Info:
    """ Info about a single piece"""
    id: int | None = None # A unique numeric ID for the piece.
    box: tuple | None = None # Bounding box for the piece in ORIGINAL image.
    contour: np.ndarray | None = None # Numpy array of points that form the contour
    side_types: list [SideType] = []
    area: int | None = None # Area of the piece in pixels in original image.
    centroid: tuple | None = None # Centroid in original image
    piece_type: PieceType | None = None # Type of the piece
    # Private class attribute tracking the count
    __instance_count = 0

    @classmethod
    def get_count(cls):
        # Safe public reader method
        return cls.__instance_count
    
    def __init__(self):
        self.id = P_Info.__instance_count
        self.box = None
        self.contour = None
        self.side_types = []
        self.area = None
        self.centroid = None
        self.piece_type = None # CORNER, EDGE, MIDDLE

        P_Info.__instance_count += 1

class J_Piece:
    """ Info about a single piece.
    Info can be pre-rotation (before we were able to rate the image to a 'straight' rotation)
    or post-rotation.
    """
    info: P_Info 
    orig: dict 
    rot: dict
    dir: dict  # Map of compass points NSEW to int index used in side_types and rot['triangles']

    @classmethod
    def connecting_sidetype(cls, side_type: SideType):
        if side_type == SideType.EDGE or side_type == SideType.CURVE:
            return None
        return SideType.TAB if side_type == SideType.BLANK else SideType.BLANK

    @classmethod
    def side_index_opposite(cls, side_index):
        return (side_index + 2) % 4


    def __init__(self, info=None):
        if info is None:
            self.info = P_Info()
        else: self.info = info
        self.orig = {
            'user_image': None, # Image or None. Orig for *only* this piece. Pre-rotation
            'inverse_transform_fn': None, # Inverse transform matrix to place point back in full original image
            'rot_center': None, # Center of rotation for user_image
            'scale_factor': 1.0 # Value used when scaling original to get piece image.
        }
        self.rot = { # Info of post-rotation image
            'rotation_angle_rad': None, # Rotation angle in radians
            'edges_image_grey': None, # Image. Rotated edges only (grey)
            'img_w': None, # Width of the image
            'img_h': None,  # Height of image
            'corners': None, # List of 2 lists of 2 corners: [[TL, TR], [BL, BR]]. Each is (corner-ness, point(x,y), outer angle in radians)
            'blank_keep_outs': None, # List of areas where blanks occur. Each is (top left point, bottom right point)
            'tab_keep_outs': None, # List of areas where tabs occur. Each is (top left point, bottom right point)
            'triangles': [], # List of triangles. (P_Triangle)
            'curve_points': [], # List of points on the curve of the piece in CLOCKWISE order.
            'side_curves': [], # Start point index and end point index in curve_points for points making up curves for NESW
            'curves_img': None # Modified image to provide just the curves used in edge matching.
        }
        self.dir = {} # Dict. maps 'NESW' to index(integer 0-3). Index used for triangle and side_types and side_curves.
                      # Will get set to NESW -> 0 1 2 3 when piece is processed (orientation is unknown), but then 
                      # may change once the piece is placed in the jigsaw.

    def set_orientation(self, dir):
        self.dir = dir

    def has_an_edge(self):
        return self.info.side_types and len(self.info.side_types) == 4 and SideType.EDGE in self.info.side_types

    def side_type_opposite(self, side_index):
        return self.info.side_types[self.side_index_opposite(side_index)]

    def get_sidetype_by_dir(self, dir:str): # dir in NESW
        index = self.dir[dir]
        return self.info.side_types[index]

    def print_edges(self):
        r = ''
        for d in 'NESW': 
            s = self.get_sidetype_by_dir(d).sideType_String()
            r = r + f"{d}:{s} "
        return r

    # compute the directional difference between two pieces and return value in number of half radians.
    # 1 = 90 degrees clockwise 2 = 180 degrees, 3 = 270 degrees
    def compute_rot_difference(self, other_piece):
        diff = { 0:0, 1:3, 2:2, 3:1, -1:1, -2:2, -3:3}
        rot_amount = self.dir['N'] - other_piece.dir['N']
        return diff[rot_amount]

    # Check that current piece direction satisfies the constraints.
    def piece_side_constraints_ok(self, constraints: dict, use_given_dir = False, given_dir = None):
        if use_given_dir: assert given_dir is not None
        for dir, st in constraints.items():
            if dir=='P': continue
            index = given_dir[dir] if use_given_dir else self.dir[dir]
            if self.info.side_types[index] != st:
                return False
        return True

    # Get all (0 to 4) dirs dicts that satisfy the given side constraints.
    # returns list of dirs, or None.
    def get_dirs_by_constraints(self, constraints: dict):
        assert len(self.dir) == 4
        result = []
        temp_dir = self.dir.copy()
        for _ in  range(4):
            if self.piece_side_constraints_ok(constraints, use_given_dir = True, given_dir = temp_dir):
                result.append(temp_dir)
            # Rotate the piece by one direction and try again
            temp_dir = temp_dir.copy()
            for d in 'NESW': temp_dir[d] = (temp_dir[d] + 1) % 4
        if len(result): return result 
        else: return None

    # return the number of radians that the piece has been rotated using the dir list
    def get_macro_rotate_rads(self):
        if self.dir['N'] == 0: return 0
        elif self.dir['E'] == 0: return 3*np.pi/2
        elif self.dir['S'] == 0: return np.pi
        elif self.dir['W'] == 0: return np.pi/2

    def get_side_curves(self, corners, curve_points):
        """ Get the actual pixel curves for each of the 4 sides NESW of the piece. This will be useful for matching pieces together later on.
        corners: [[TL, TR], [BL, BR]].
        curve_points: list of points on the curve of the piece. Used for matching pieces together.
        """
        print(f"get_side_curves: have {len(curve_points)} points in curve_points")
        side_curves = []
        if len(corners) != 2 or len(corners[0]) != 2 or len(corners[1]) != 2:
            raise ValueError(f"Invalid corners format. Expected [[TL, TR], [BL, BR]]. Got {corners}")
        # Get the 4 corners
        TL = (int(corners[0][0][1][0]), int(corners[0][0][1][1]))
        TR = (int(corners[0][1][1][0]), int(corners[0][1][1][1]))
        BL = (int(corners[1][0][1][0]), int(corners[1][0][1][1]))
        BR = (int(corners[1][1][1][0]), int(corners[1][1][1][1]))
        cornerL = [TL,TR,BR,BL,TL]
        for ix,start_corner in enumerate(cornerL):
            if ix == 4: break
            end_corner = cornerL[ix+1]
            #print(f"Find line from {start_corner} to {end_corner}")
            for c in (start_corner, end_corner):
                assert c in curve_points,f"get_side_curves: corner {c} not found in curve_points"
            start_pos = 0
            while curve_points[start_pos] != start_corner: start_pos = (start_pos + 1) % len(curve_points)
            end_pos = start_pos
            while curve_points[end_pos] != end_corner: end_pos = (end_pos + 1) % len(curve_points)
            side_curves.append((start_pos, end_pos))
            print(f"Side curve for {'NESW'[ix]} has start curve index {start_pos} {curve_points[start_pos]} and end curve index {end_pos} {curve_points[end_pos]}")
        return side_curves

    def get_curve_points_by_index(self, side_index):
        """ Given curve index (0-3), return the actual list of pixels for that curve.
        """
        if not self.rot['side_curves'] or len(self.rot['side_curves']) != 4:
            raise ValueError("Side curves have not been computed yet.")
        start_idx, end_idx = self.rot['side_curves'][side_index]
        curve_points = self.rot['curve_points']
        if start_idx < 0 or end_idx < 0 or start_idx >= len(curve_points) or end_idx >= len(curve_points):
            raise IndexError(f"Curve point indices out of range: start_idx={start_idx}, end_idx={end_idx}, curve_points length={len(curve_points)}")
        # Handle wrap-around if necessary
        if start_idx <= end_idx:
            return curve_points[start_idx:end_idx + 1]
        else:
            return curve_points[start_idx:] + curve_points[:end_idx + 1]


    def get_curve_points_for_dir(self, dir):
        """ Given direction (NESW)  return the actual list of pixels for that curve.
        """
        if dir not in self.dir:
            raise ValueError(f"Invalid direction {dir}. Must be one of 'N', 'E', 'S', or 'W'.   Perhaps it's not set yet???")
        side_index = self.dir[dir]
        return self.get_curve_points_by_index(side_index)
    
    def get_curve_image(self, dir):
        curve_points = self.get_curve_points_for_dir(dir)
        if not curve_points:
            return np.array([])
        # get bounding box for the points (TL, BR)
        tl, br = get_bbox_from_points(curve_points)
        img_w = abs(tl[0] - br[0]) + 2
        img_h = abs(tl[1] - br[1]) + 2    
        curve_img = np.zeros((img_h, img_w), dtype=np.uint8)
        for pt in curve_points: 
            x = pt[0] - tl[0] + 1
            y = pt[1] - tl[1] + 1
            curve_img[y, x] = 255
        return curve_img

class Jigsaw:
    images: dict
    unplaced: list [ J_Piece ] # Unplaced pieces
    placed: list[ list [J_Piece | None] ] # list of rows. Each row is a list of pieces. 0,0 = top left.
    dim: list[int] # Dimensions of the puzzle. 0 = width, 1 = height
    num_pieces: int # Total number of pieces in the puzzle

    def __init__(self):
        # Initialize any necessary properties here
        self.images = {'originals': []} # All images used
        self.unplaced = [] # Unplaced pieces
        self.placed = [] # gird. Index as [y][x]
        self.dim = []
        self.num_pieces = 0
        pass

    def set_dim(self, height:int, width:int):
        self.dim = [width, height]
        self.placed = [[None for _ in range(width)] for _ in range(height)]
        self.num_pieces = height * width

    def location_is_placeable(self, x,y): 
        """ at least one adjacent piece must be placed for this to be placeable"""
        for adj in ((-1,0), (1,0), (0,-1), (0,1)):
            xp = x + adj[0]
            yp = y + adj[1]
            if xp <0 or xp >= self.dim[0] or yp <0 or yp >= self.dim[1]: continue
            if self.placed[yp][xp]: return True
        return False
    
    def set_order(self, pieces):
        """Given a list of pieces, order them from top left to bottom right, going row by row.
           Use the centroid to determine location.
           This is really just a debugging tool as it makes it easier to determine correct
           piece matching if you know the ID of the adjacent pieces."""
        for p in pieces:
            print(f"Piece ID {p.info.id} has centroid {p.info.centroid}")
        centroids = [p.info.centroid for p in pieces]
        # get bbox of all centroids.
        centroid_bbox = get_bbox_from_points(centroids)
        assert centroid_bbox is not None, "Do not have valid centroid bbox"
        bbox_w = int(abs(centroid_bbox[1][0] - centroid_bbox[0][0]))
        bbox_h = int(abs(centroid_bbox[1][1] - centroid_bbox[0][1]))
        print(f"bbox for centroids is {centroid_bbox}, w={bbox_w} h={bbox_h}")
        xdim, ydim = self.dim[0], self.dim[1]
        new_order = []; new_id = 0
        row_height = bbox_h // (ydim - 1)
        for row_id in range(ydim):
            row_y_min = row_id * row_height - row_height // 2 + centroid_bbox[0][1]
            row_y_max = row_y_min + row_height
            row_pieces = [ p for p in pieces if (p.info.centroid[1] >= row_y_min and p.info.centroid[1] <= row_y_max) ]
            row_pieces.sort(key=lambda x: x.info.centroid[0])
            for p in row_pieces:
                p.info.id = new_id
                new_id += 1
            new_order.extend(row_pieces)
            # print(f"Row {row_y_min}:{row_y_max} = ")
            # for p in row_pieces: print(f"{p.info.id} x={p.info.centroid[0]}  ",end='')
            # print()

        assert len(new_order) == self.num_pieces, f"Expected {self.num_pieces} pieces in new order, got {len(new_order)}"     
        return new_order


    def get_placed_constraints(self, x:int, y:int) -> dict :
        constraints = {}
        if x==0: constraints['W'] = SideType.EDGE
        else: 
            if self.placed[y][x-1] is not None: constraints['W'] = self.placed[y][x-1].get_sidetype_by_dir('E').get_connecting_type()

        if x==(self.dim[0]-1): constraints['E'] = SideType.EDGE
        else: 
            if self.placed[y][x+1] is not None: constraints['E'] = self.placed[y][x+1].get_sidetype_by_dir('W').get_connecting_type()

        if y==0: constraints['N'] = SideType.EDGE
        else: 
            if self.placed[y-1][x] is not None: 
                sidetype_N = self.placed[y-1][x].get_sidetype_by_dir('S')
                constraints['N'] = sidetype_N.get_connecting_type()
                print(f"      Piece North has South type as {sidetype_N} and so connecting type is {constraints['N']}")                
                # constraints['N'] = self.placed[y-1][x].get_sidetype_by_dir('S').get_connecting_type()

        if y==(self.dim[1]-1): constraints['S'] = SideType.EDGE
        else: 
            if self.placed[y+1][x] is not None: constraints['S'] = self.placed[y+1][x].get_sidetype_by_dir('N').get_connecting_type()


        # Set piece type constraint
        constraints['P'] = [PieceType.MIDDLE]

        # Check for corner
        for xx in (0, self.dim[0]-1):
            for yy in (0, self.dim[1]-1):
                if x==xx and y==yy:
                    constraints['P'] = [PieceType.CORNER]
                    return constraints

        # Check for edge
        for xx in (0, self.dim[0]-1):
            for yy in (0, self.dim[1]-1):
                if x==xx or y==yy:
                    constraints['P'] = [PieceType.EDGE]
                    return constraints

        return constraints

    def place_piece(self, piece, x, y, dir):
        piece.set_orientation(dir)
        self.placed[y][x] = piece
        print(f"Adding {str(piece.info.piece_type)} piece {piece.info.id} to grid at ({x},{y}): {piece.print_edges()}")
        self.unplaced.remove(piece)

    def place_top_edge(self, top_edge):
        """ We constructed param top_edge assuming that it might be the top edge,
        but it could be the left (or right) edge."""
        if self.dim[0] != self.dim[1]:
            raise ValueError("Only square jigsaw puzzles are currently supported")
        for i,p in enumerate(top_edge):
            self.placed[0][i] = p
        print("The first edge has now been moved to be the top edge.")
        return

    def get_surrounding_pieces(self,x:int, y:int):
        """ Return dict of surrounding pieces."""
        surrounding_pieces = { 'W':None, 'N':None, 'E':None, 'S':None}
        if y > 0: 
            if self.placed[y-1][x] is not None: surrounding_pieces['N'] = self.placed[y-1][x]
        if y < self.dim[1] - 1:
            if self.placed[y+1][x] is not None: surrounding_pieces['S'] = self.placed[y+1][x]
        if x > 0: 
            if self.placed[y][x-1] is not None: surrounding_pieces['W'] = self.placed[y][x-1]
        if x < self.dim[0] - 1:
            if self.placed[y][x+1] is not None: surrounding_pieces['E'] = self.placed[y][x+1]
        return surrounding_pieces


    def compute_tlx_tly_for_piece(self, x:int, y:int):
        """ Compute the top left x,y coordinates for the piece at (x,y) in the jigsaw grid.
        If there is a placed piece to the left then tlx is the sum of the bounding boxes of all placed pieces to the left.
        Else if there is a piece above then tly is the sum of the bounding boxes of all placed pieces above.
        """
        tlx = 0
        tly = 0
        if x > 0 and self.placed[y][x-1] is not None:
                tlx = self.compute_tlx_tly_for_piece(x-1,y)[0] + self.placed[y][x-1].rot['bounding_box'][1][0]
                tly = self.placed[y][x-1].rot['bounding_box'][1][1]
        elif y > 0 and self.placed[y-1][x] is not None:
                tly = self.compute_tlx_tly_for_piece(x,y-1)[1] + self.placed[y-1][x].rot['bounding_box'][1][1]
                tlx = self.placed[y-1][x].rot['bounding_box'][1][0]
        else:
            assert (x == 0 and y == 0), "Cannot determine tlx, tly as no adjacent piece found."
        return (tlx, tly)

    def create_image_of_jigsaw(self):
        """ Create an image representation of the current jigsaw state. """
        # Set image height and width
        ih = 2000
        iw = int(ih * self.dim[0] / self.dim[1])
        approx_piece_w = iw // self.dim[0]
        # approx_piece_h = ih // self.dim[1]
        # print(f"Creating image of jigsaw with approx piece size {approx_piece_w}x{approx_piece_h}")
        main_img = np.zeros((self.dim[1]*approx_piece_w, self.dim[0]*approx_piece_w, 4), dtype=np.uint8)
        for y in range(self.dim[1]):
            for x in range(self.dim[0]):
                piece = self.placed[y][x]
                if piece is not None:
                    macro_rotate_rads = piece.get_macro_rotate_rads() # pi/2, 0, 3*pi/2, pi
                    # print(f"Macro rotate for {x},{y} is {np.degrees(macro_rotate_rads)}")
                    # Rotate the piece's edges image by the macro rotation
                    rot_img = rotate_image(piece.rot["edges_image_grey"], macro_rotate_rads)
                    # scale back to original size
                    scale_factor = piece.orig['scale_factor'] * ( rot_img.shape[1] / approx_piece_w )
                    # print(f"Image shape[1] = {rot_img.shape[1]}, approx_piece_w = {approx_piece_w}, scale_factor = {scale_factor}")
                    scaled_img = cv2.resize(rot_img, (0, 0), fx=1.0/scale_factor, fy=1.0/scale_factor, interpolation=cv2.INTER_NEAREST)
                    # print(f"Scaled image by {1.0/scale_factor}")
                    # (tlx, tly) = self.compute_tlx_tly_for_piece(x, y)
                    # main_img = scale_and_place_foreground_with_background(scaled_img, main_img, (tlx+10, tly+10), None)
                    main_img = scale_and_place_foreground_with_background(scaled_img, main_img, (x*approx_piece_w, y*approx_piece_w), None)
                    cv2.putText(main_img, f"{piece.info.id}", (int((x+0.36)*approx_piece_w), int((y+0.4)*approx_piece_w)) , cv2.FONT_HERSHEY_SIMPLEX, 2.0, (100, 100, 100), 5)

        return main_img