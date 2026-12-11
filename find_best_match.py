import cv2
import numpy as np
from fl_match_curves import match_two_curves
from fl_types import J_Piece, PieceType, SideType
from show_matching_pair import show_matching_pair
from fl_core import show_image, rotate_list_of_points, rotate_point, translate_points, show_list_of_points

opp_dir = { 'N':'S', 'W':'E', 'S':'N', 'E':'W'}

# Given pieces p1 and p2 where p1 connects to p2 on p1's 'dir' side (dir in NESW),
# compute the quality of the triangle match.
def compute_triangle_match(p1: J_Piece, p2:J_Piece, dir:str, debug=False):
    p1_idx = p1.dir[dir]
    p2_idx = p2.dir[opp_dir[dir]]
    p1_triangle = p1.rot['triangles'][p1_idx]
    p2_triangle = p2.rot['triangles'][p2_idx]

    # Calculate how well p2_triangle matches p1_triangle

    # Show angles.
    # print(f"Piece {piece.info.id} angles: ",end='')
    # for angle in p1_triangle.angles: print(f"{angle:4.2f} ",end='')
    # print(f"\nPiece {target_piece.info.id} angles: ", end='')
    # for angle in p2_triangle.angles: print(f"{angle:4.2f} ",end='')
    # print()

    angle_diff = sum(abs(p1_triangle.angles[i] - p2_triangle.angles[i]) for i in range(3)) * 100

    # Base length difference
    base_diff = abs(p1_triangle.lengths[2] - p2_triangle.lengths[2])
    # Leg lengths difference

    leg_diff = abs(p1_triangle.lengths[0] - p2_triangle.lengths[0]) + abs(p1_triangle.lengths[1] - p2_triangle.lengths[1])
    
    match_value = base_diff + leg_diff + angle_diff

    return match_value

def  get_curve_match_value(piece, placed_piece, dir, debug=False):
    """dir is the side (NESW) of the candidate piece that could match with the placed piece"""

    # Need to get the index of the actual curve on the placed piece (not the dir)
    placed_piece_side_index = placed_piece.dir[opp_dir[dir]] # 0 - 3 where 0 was North side BEFORE rotation, 1 was East etc.

    # Get curve index of the matching side on the candidate piece.
    candidate_side_index = piece.dir[dir]

    # Need to rotate the candidate side so that it is on the OPPOSITE side to the placed curve.
    # So if the placed curve is located at side 1 then we need to rotate the candidate side to be at
    # place 3.  Number of 90 degree rots = ((target_side + 4) - current side) % 4

    # First compute the target side for the candidate: it's the side opposite the placed piece.
    candidate_target_side = (placed_piece_side_index + 2) % 4 

    num_90_cw_rots = ((candidate_target_side + 4) - candidate_side_index) % 4

    # print(f"Placed curve is side index {placed_piece_side_index}. Candidate is side index {candidate_side_index} and must go to side {candidate_target_side} so rot {num_90_cw_rots} 90 degree cw rots")

    piece_macro_rot = num_90_cw_rots * 90
    candidate_curve_points = piece.get_curve_points_by_index(candidate_side_index)
    placed_curve_points = placed_piece.get_curve_points_by_index(placed_piece_side_index)

    # Rotate the candidate curve by the computed amount.
    # print(f"Rotate candidate by {piece_macro_rot} degrees around pivot {candidate_curve_points[0]}")
    candidate_rotated = rotate_list_of_points(candidate_curve_points, piece_macro_rot, pivot=candidate_curve_points[0])
    #candidate_rotated90 = rotate_list_of_points(candidate_curve_points, 90, pivot=candidate_curve_points[0])
    #candidate_rotated180 = rotate_list_of_points(candidate_curve_points, 180, pivot=candidate_curve_points[0])
    #print(f"After rotation end points for candidate: {candidate_rotated[0]} -> {candidate_rotated[-1]}")

    # if piece.info.id == 6 and placed_piece.info.id == 0:
    #     show_list_of_points(candidate_curve_points, text="Candidate pre-rotation", max_side=1400, scale = 2.0)
    #     show_list_of_points(candidate_rotated90, text="Candidate rotated 90", max_side=1400, scale = 2.0)
    #     show_list_of_points(candidate_rotated180, text="Candidate rotated 180", max_side=1400, scale = 2.0)
    #     show_list_of_points(candidate_rotated, text="Candidate rotated", max_side=1400, scale = 2.0)

    # Ensure that all points on the curve are positive in X and Y
    placed_curve_points = translate_points(placed_curve_points)
    candidate_rotated = translate_points(candidate_rotated)
    #print(f"After translation end points for candidate: {candidate_rotated[0]} -> {candidate_rotated[-1]}")

    # OK, the 2 curves are in the same general direction (X or Y) but the points
    # might be going in the opposite directions. If so, correct it.
    if dir in 'NS': # curves in X dir
        if placed_curve_points[-1][0] < placed_curve_points[0][0]: placed_curve_points.reverse()
        if candidate_rotated[-1][0] < candidate_rotated[0][0]: candidate_rotated.reverse()
    else: # curves in Y direction
        if placed_curve_points[-1][1] < placed_curve_points[0][1]: placed_curve_points.reverse()
        if candidate_rotated[-1][1] < candidate_rotated[0][1]: candidate_rotated.reverse()

    #print("    Curves should now have same dir and ordering (LtoR or TtoB) and be positive")
    # print(f"    Candidate: {placed_curve_points[0]} -> {placed_curve_points[-1]}.    Placed: {candidate_rotated[0]} -> {candidate_rotated[-1]}")
    max_x = max(max(x for x, _ in placed_curve_points), max(x for x, _ in candidate_rotated))
    max_y = max(max(y for _, y in placed_curve_points), max(y for _, y in candidate_rotated))

    # print(f"    Candidate: {candidate_rotated[0]} -> {candidate_rotated[-1]}.    Placed: {placed_curve_points[0]} -> {placed_curve_points[-1]}")


    # create blank image big enough to hold both curves
    if debug:
        curves_img  = np.zeros((max_y+10, max_x+10, 3), dtype=np.uint8)
        for x,y in placed_curve_points:curves_img[y,x] = (0,255,0)
        for x,y in candidate_rotated:curves_img[y,x] = (0,0,255)
        show_image(curves_img, "curves",max_side=1400, scale = 2.0, wait_for_key=True)

    # compute curve similarity
    curve_similarity = match_two_curves(placed_curve_points, candidate_rotated)

    return curve_similarity

# Compute the quality of the match for the given piece, given the surrounding pieces.
# surrounding_pieces is a map from direction (NESW) to either None or the piece that 
# connected at that direction.
def get_match_quality(piece, surrounding_pieces, debug=False):

    match_value = float(0.0)
    # For each side of the piece, compute a match value based on how well it fits
    # the adjacent piece.
    number_of_sides_compared = 0
    for dir, other_piece in surrounding_pieces.items(): # key is in NESW
        if not other_piece: continue
        # print(f"     Trying dir {dir} against piece {other_piece.info.id}")

        # match_difference = compute_triangle_match(piece, other_piece, dir, debug)
        # match_value += match_difference

        curve_match_value = get_curve_match_value(piece,other_piece,dir, debug)
        match_value += curve_match_value
        number_of_sides_compared += 1

    # print(f"    -- Match value for piece {piece.info.id} is {match_value} ")
    return number_of_sides_compared, match_value

# Given the one-to-four pieces surrounding an unplaced location, as well as the side
# constraints of that location, find the best matching piece from a list of possibles.
# Return the piece and the desired rotation dictionary.
# Best match has lowest value.
# Always prefer locations that have more surrounding placed pieces.
def find_best_match_given_surrounding_pieces(surrounding_pieces, constraints, possibles, debug=False):
    best_piece = None
    best_score = float('inf')
    best_dir = None  # rotation for the best piece.
    best_num_sides = 0

    for c,v in constraints.items(): print(f"  Constraint {c} is {v}")
    for possible in possibles:
        # print(f"  -- Looking at piece {possible.info.id} of type {possible.info.piece_type}")
        if possible.info.piece_type not in constraints['P']: continue

        # get all the possible (1-4) different piece rotations that meet the constraints.
        possible_dirs = possible.get_dirs_by_constraints(constraints)
        if not possible_dirs: continue

        # We have at LEAST one rotation that meets the constraints.
        print(f"  -- Trying possible piece {possible.info.id}")

        # Save original rotation (dir)
        orig_dir = possible.dir.copy()

        for possible_dir in possible_dirs:
            # Set the piece direction
            possible.set_orientation(possible_dir)

            # calculate the quality of the match using the surrounding pieces.
            number_of_sides_compared, match_quality = get_match_quality(possible, surrounding_pieces, debug)

            if number_of_sides_compared > best_num_sides or ( number_of_sides_compared == best_num_sides and match_quality < best_score): # smaller is better
                print(f"  Found smaller match deviation: {match_quality} for piece {possible.info.id}. NUm sides = {number_of_sides_compared}")
                best_num_sides = number_of_sides_compared
                best_score = match_quality
                best_piece = possible
                best_dir = possible_dir

        # restore original dir.
        possible.set_orientation(orig_dir)

    best_score = best_score/best_num_sides if best_num_sides > 0 else float('inf')

    return (best_piece, best_dir, best_score, best_num_sides)


