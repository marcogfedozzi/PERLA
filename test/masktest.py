import torch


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

def main():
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
    main()