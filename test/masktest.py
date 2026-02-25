import torch
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import random

def mask_correlated_samples(batch_size, num_heads) -> torch.Tensor:
    """
    mask_correlated_samples takes the int batch_size
    and returns an torch tensor of size [num_heads*2*batchsize, num_heads*2*batchsize]
    which masks the entries that are the same image or
    the corresponding positive contrast
    """
    total_size = num_heads * 2 * batch_size
    mask = torch.ones(total_size, total_size, dtype=torch.bool)
    mask.fill_diagonal_(0)

    # fill off-diagonals corresponding to positive samples
    # This fills the diagonals of each block in the diagonal of the
    # block matrix, with each block of size 2*batch_size x 2*batch_size 
    for head_idx in range(num_heads):
        head_offset = head_idx * 2 * batch_size
        for i in range(batch_size):
            mask[head_offset + i, head_offset + batch_size + i] = 0
            mask[head_offset + batch_size + i, head_offset + i] = 0

        # cross-head positives
        for other_head_idx in range(head_idx, num_heads):
            if other_head_idx == head_idx:
                continue
            other_head_offset = other_head_idx * 2 * batch_size
            for i in range(batch_size):
                # x^i with x^j for i!=j
                mask[head_offset + i, other_head_offset + i] = 0
                mask[other_head_offset + i, head_offset + i] = 0
                # x^i_k with x^j_k for i!=j
                mask[head_offset + batch_size + i, other_head_offset + batch_size + i] = 0
                mask[other_head_offset + batch_size + i, head_offset + batch_size + i] = 0

    return mask



def test_negative_mask_visualization():
    print("Generating test data...")
    
    # --- 1. Configuration ---
    BATCH_SIZE = 128
    NUM_HEADS = 1 # Using 1 head to keep the plot simple (Total size 256x256)
    IGNORE_RADIUS = -1 # Neighbors within +/- 10 steps are ignored
    NUM_TRAJ = 32 # We have 4 trajectories (IDs: 0, 1, 2, 3)
    TIME_LEN = 360 # Each trajectory has 360 time steps (0 to 359)
    
    # --- 2. Data Generation (Unique Traj/Time pairs) ---
    # We generate all valid combinations and sample from them to ensure uniqueness
    # Traj IDs: [0, 3], Time: [0, 359]
    possible_pairs = [(t, time) for t in range(NUM_TRAJ) for time in range(TIME_LEN)]
    
    # Sample batch_size pairs
    selected_pairs = random.sample(possible_pairs, BATCH_SIZE)
    
    # sort them so the plot has structure (Trajectories grouped together)
    # Primary sort: Trajectory ID, Secondary sort: Time
    selected_pairs.sort(key=lambda x: (x[0], x[1]))
    
    traj_ids = torch.tensor([p[0] for p in selected_pairs])
    time_indices = torch.tensor([p[1] for p in selected_pairs])
    
    # Mock Embeddings (x and y) - Random vectors
    x = torch.randn(BATCH_SIZE, 64)
    y = torch.randn(BATCH_SIZE, 64)
    
    # --- 3. Replicating the Logic from the Loss Class ---
    # We replicate the logic here to extract the mask for plotting
    
    num_views = NUM_HEADS * 2 # = 2
    total_size = BATCH_SIZE * num_views # = 256
    
    # A. Expand Metadata
    # In the loss, args are concatenated (x then y). 
    # So the metadata must be repeated: [traj_ids, traj_ids]
    traj_expanded = traj_ids.repeat(num_views)
    time_expanded = time_indices.repeat(num_views)
    
    # B. Calculate Structural Mask (The standard SimCLR mask)
    # "False" means it's a positive pair or self (invalid negative)
    structural_mask = torch.ones(total_size, total_size, dtype=torch.bool)
    structural_mask.fill_diagonal_(0)
    
    # Mask out the positive pairs (i.e., x[0] vs y[0])
    for i in range(BATCH_SIZE):
        structural_mask[i, BATCH_SIZE + i] = 0
        structural_mask[BATCH_SIZE + i, i] = 0
        
    # C. Calculate Dynamic "Bad Neighbor" Mask
    # 1. Identify entries from same trajectory
    is_diff_traj = traj_expanded[:, None] != traj_expanded[None, :] 
    is_same_traj = ~is_diff_traj
    
    # 2. Identify entries close in time
    time_diff = (time_expanded[:, None] - time_expanded[None, :]).abs()
    
    if IGNORE_RADIUS < 0:
        # Ignore ALL samples from same trajectory (infinite radius)
        is_bad_neighbor = is_same_traj
    else:
        # Ignore samples from same trajectory within radius
        is_close_time = time_diff <= IGNORE_RADIUS
        is_bad_neighbor = is_same_traj & is_close_time

    _close_pairs = is_bad_neighbor.sum().item() / 2 - total_size # Each pair is counted twice (i,j) and (j,i), remove self-pairs, and remove positives
    _all_pairs = total_size * (total_size - 1) / 2
    print(f"there are {_close_pairs} out of {_all_pairs} pairs that are close in time (within radius {IGNORE_RADIUS})")
    print(f"that's {_close_pairs / _all_pairs * 100:.2f}% of all pairs")
    # 3. Combine: It is a "Bad Neighbor" if Same Traj AND Close Time
    
    # D. Final Mask calculation
    # A Valid Negative is: Structurally Negative AND NOT a Bad Neighbor
    final_valid_mask = structural_mask & (~is_bad_neighbor)

    # --- 4. Plotting ---
    plt.figure(figsize=(12, 10))
    
    # We use Seaborn heatmap. 
    # White/Light = True (Valid Negative)
    # Black/Dark = False (Ignored / Positive / Self)
    
    # Let's map to integers for better colorbar:
    # 1 = Valid Negative
    # 0 = Ignored (Bad Neighbor or Positive/Self)
    map_to_plot = final_valid_mask.int().numpy()
    
    ax = sns.heatmap(map_to_plot, cbar=False, square=True, cmap="Greys_r")
    
    plt.title(f"Negative Mask Visualization (Sorted by Traj, then Time)\nBatch={BATCH_SIZE}, Radius={IGNORE_RADIUS}")
    plt.xlabel("Index in Concatenated Batch [x, y]")
    plt.ylabel("Index in Concatenated Batch [x, y]")
    
    # Add separating lines for the Views (x vs y)
    plt.axhline(BATCH_SIZE, color='red', linewidth=2)
    plt.axvline(BATCH_SIZE, color='red', linewidth=2)
    
    # Annotate regions
    plt.text(10, BATCH_SIZE - 10, "View 1 (x)", color='red', fontweight='bold')
    plt.text(10, 2*BATCH_SIZE - 10, "View 2 (y)", color='red', fontweight='bold')
    
    print(f"Plot generated. Data sorted by Trajectory ID to show block structure.")
    print(f"Top-Left Quadrant: x vs x negatives.")
    print(f"Top-Right Quadrant: x vs y negatives.")
    print(f"Dark diagonal bands indicate the '{IGNORE_RADIUS}' time step radius being masked out.")
    plt.show()

def _test_masked_similarity_extraction():
    batch_size = 3
    num_heads = 1
    mask = mask_correlated_samples(batch_size, num_heads)

    mask2 = mask.logical_not().fill_diagonal_(0)
    #print(mask.int())
    
    print(mask.int())
    print(mask2.int())
    print(torch.triu(mask.logical_not(), 1).int())
    v = torch.cat([torch.randn(batch_size, 2) for _ in range(num_heads * 2)], dim=0)
    print(v)
    sim = torch.cosine_similarity(v[:, None].float(), v[None, :].float(), dim=-1)
    print(sim)
    
    print(sim[mask2].reshape(num_heads * 2 * batch_size, -1))


if __name__ == "__main__":
    test_negative_mask_visualization()