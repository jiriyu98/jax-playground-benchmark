use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::slice;
use std::sync::OnceLock;

const SIZE: usize = 11;
const CELLS: usize = SIZE * SIZE;
const ACTIONS: usize = CELLS + 1;
const NODES: usize = CELLS + 2;
const OBSERVATION_SIZE: usize = CELLS * 4;
const NEIGHBOR_ROWS: [isize; 6] = [0, 1, -1, 1, -1, 0];
const NEIGHBOR_COLS: [isize; 6] = [-1, -1, 0, 0, 1, 1];

static HEX_THREAD_POOL: OnceLock<ThreadPool> = OnceLock::new();

fn thread_count(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    }
}

fn build_thread_pool(requested: usize) -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(thread_count(requested))
        .build()
        .expect("failed to create the Rust Hex thread pool")
}

fn hex_thread_pool() -> &'static ThreadPool {
    HEX_THREAD_POOL.get_or_init(|| build_thread_pool(0))
}

#[no_mangle]
pub extern "C" fn hex_init_thread_pool(requested_threads: usize) -> usize {
    HEX_THREAD_POOL
        .get_or_init(|| build_thread_pool(requested_threads))
        .current_num_threads()
}

fn find_root(parent: &mut [i32], mut node: usize) -> usize {
    while parent[node] as usize != node {
        let parent_node = parent[node] as usize;
        let grandparent = parent[parent_node] as usize;
        parent[node] = grandparent as i32;
        node = grandparent;
    }
    node
}

fn union(parent: &mut [i32], rank: &mut [u8], left: usize, right: usize) {
    let mut left_root = find_root(parent, left);
    let mut right_root = find_root(parent, right);
    if left_root == right_root {
        return;
    }
    if rank[left_root] < rank[right_root] {
        std::mem::swap(&mut left_root, &mut right_root);
    }
    parent[right_root] = left_root as i32;
    if rank[left_root] == rank[right_root] {
        rank[left_root] += 1;
    }
}

fn color_sets<'a>(
    parents: &'a mut [i32],
    ranks: &'a mut [u8],
    color: usize,
) -> (&'a mut [i32], &'a mut [u8]) {
    let start = color * NODES;
    let end = start + NODES;
    (&mut parents[start..end], &mut ranks[start..end])
}

fn reset_sets(parents: &mut [i32], ranks: &mut [u8]) {
    for color in 0..2 {
        let (parent, rank) = color_sets(parents, ranks, color);
        for (index, item) in parent.iter_mut().enumerate() {
            *item = index as i32;
        }
        rank.fill(0);
    }
}

fn union_borders(parent: &mut [i32], rank: &mut [u8], color: usize, index: usize) {
    let row = index / SIZE;
    let col = index % SIZE;
    if color == 0 {
        // Color zero connects the top and bottom edges.
        if row == 0 {
            union(parent, rank, index, CELLS);
        }
        if row == SIZE - 1 {
            union(parent, rank, index, CELLS + 1);
        }
    } else {
        // Color one connects the left and right edges.
        if col == 0 {
            union(parent, rank, index, CELLS);
        }
        if col == SIZE - 1 {
            union(parent, rank, index, CELLS + 1);
        }
    }
}

fn neighbors(index: usize) -> [Option<usize>; 6] {
    let row = (index / SIZE) as isize;
    let col = (index % SIZE) as isize;
    let mut result = [None; 6];
    for slot in 0..6 {
        let next_row = row + NEIGHBOR_ROWS[slot];
        let next_col = col + NEIGHBOR_COLS[slot];
        if (0..SIZE as isize).contains(&next_row) && (0..SIZE as isize).contains(&next_col) {
            result[slot] = Some((next_row as usize) * SIZE + next_col as usize);
        }
    }
    result
}

fn rebuild_sets(board: &[i8], parents: &mut [i32], ranks: &mut [u8]) {
    reset_sets(parents, ranks);
    for index in 0..CELLS {
        let stone = board[index];
        if stone == 0 {
            continue;
        }
        let color = (stone - 1) as usize;
        let (parent, rank) = color_sets(parents, ranks, color);
        for neighbor in neighbors(index).into_iter().flatten() {
            if neighbor > index && board[neighbor] == stone {
                union(parent, rank, index, neighbor);
            }
        }
        union_borders(parent, rank, color, index);
    }
}

fn encode_one(
    board: &[i8],
    step_count: u32,
    terminated: u8,
    observation: &mut [u8],
    legal_mask: &mut [u8],
) {
    let current_color = (step_count % 2) as i8;
    for index in 0..CELLS {
        let stone = board[index];
        let offset = index * 4;
        observation[offset] = u8::from(stone == current_color + 1);
        observation[offset + 1] = u8::from(stone != 0 && stone != current_color + 1);
        observation[offset + 2] = current_color as u8;
        observation[offset + 3] = u8::from(step_count == 1);
        legal_mask[index] = if terminated != 0 {
            1
        } else {
            u8::from(stone == 0)
        };
    }
    legal_mask[CELLS] = if terminated != 0 {
        1
    } else {
        u8::from(step_count == 1)
    };
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[no_mangle]
pub unsafe extern "C" fn hex_init_batch(
    batch_size: usize,
    seed: u64,
    boards: *mut i8,
    step_counts: *mut u32,
    terminated: *mut u8,
    parents: *mut i32,
    ranks: *mut u8,
    observations: *mut u8,
    legal_masks: *mut u8,
) {
    let boards = slice::from_raw_parts_mut(boards, batch_size * CELLS);
    let step_counts = slice::from_raw_parts_mut(step_counts, batch_size);
    let terminated = slice::from_raw_parts_mut(terminated, batch_size);
    let parents = slice::from_raw_parts_mut(parents, batch_size * 2 * NODES);
    let ranks = slice::from_raw_parts_mut(ranks, batch_size * 2 * NODES);
    let observations = slice::from_raw_parts_mut(observations, batch_size * OBSERVATION_SIZE);
    let legal_masks = slice::from_raw_parts_mut(legal_masks, batch_size * ACTIONS);

    for env in 0..batch_size {
        let board_start = env * CELLS;
        let parent_start = env * 2 * NODES;
        let rank_start = env * 2 * NODES;
        boards[board_start..board_start + CELLS].fill(0);
        step_counts[env] = 0;
        terminated[env] = 0;
        let mut random_state = seed ^ ((env as u64 + 1) * 0x9e3779b97f4a7c15);
        // Consume a random bit to preserve randomized seat ordering in the state seed.
        let _seat_order = next_random(&mut random_state) & 1;
        reset_sets(
            &mut parents[parent_start..parent_start + 2 * NODES],
            &mut ranks[rank_start..rank_start + 2 * NODES],
        );
        let obs_start = env * OBSERVATION_SIZE;
        let mask_start = env * ACTIONS;
        encode_one(
            &boards[board_start..board_start + CELLS],
            0,
            0,
            &mut observations[obs_start..obs_start + OBSERVATION_SIZE],
            &mut legal_masks[mask_start..mask_start + ACTIONS],
        );
    }
}

fn step_one(
    action: i32,
    board: &mut [i8],
    step_count: &mut u32,
    terminated: &mut u8,
    parents: &mut [i32],
    ranks: &mut [u8],
    reward: &mut f32,
    done: &mut u8,
    observation: &mut [u8],
    legal_mask: &mut [u8],
) {
    *reward = 0.0;
    *done = *terminated;

    if *terminated == 0 {
        let color = (*step_count % 2) as usize;
        let is_swap = action == CELLS as i32 && *step_count == 1;
        let is_place = action >= 0 && action < CELLS as i32 && board[action as usize] == 0;
        if is_swap {
            if let Some(index) = board.iter().position(|stone| *stone != 0) {
                let row = index / SIZE;
                let col = index % SIZE;
                let swapped = col * SIZE + row;
                // The pie rule transfers ownership of the opening stone.
                let stone = 3 - board[index];
                board[index] = 0;
                board[swapped] = stone;
                *step_count += 1;
                rebuild_sets(board, parents, ranks);
            } else {
                *terminated = 1;
                *reward = -1.0;
            }
        } else if is_place {
            let index = action as usize;
            board[index] = (color + 1) as i8;
            let (parent, rank) = color_sets(parents, ranks, color);
            for neighbor in neighbors(index).into_iter().flatten() {
                if board[neighbor] == (color + 1) as i8 {
                    union(parent, rank, index, neighbor);
                }
            }
            union_borders(parent, rank, color, index);
            *step_count += 1;
            let left = find_root(parent, CELLS);
            let right = find_root(parent, CELLS + 1);
            if left == right {
                *terminated = 1;
                *reward = 1.0;
            }
        } else {
            *step_count += 1;
            *terminated = 1;
            *reward = -1.0;
        }
    }

    *done = *terminated;
    encode_one(board, *step_count, *terminated, observation, legal_mask);
}

#[no_mangle]
pub unsafe extern "C" fn hex_step_batch(
    batch_size: usize,
    actions: *const i32,
    boards: *mut i8,
    step_counts: *mut u32,
    terminated: *mut u8,
    parents: *mut i32,
    ranks: *mut u8,
    rewards: *mut f32,
    dones: *mut u8,
    observations: *mut u8,
    legal_masks: *mut u8,
) {
    let actions = slice::from_raw_parts(actions, batch_size);
    let boards = slice::from_raw_parts_mut(boards, batch_size * CELLS);
    let step_counts = slice::from_raw_parts_mut(step_counts, batch_size);
    let terminated = slice::from_raw_parts_mut(terminated, batch_size);
    let parents = slice::from_raw_parts_mut(parents, batch_size * 2 * NODES);
    let ranks = slice::from_raw_parts_mut(ranks, batch_size * 2 * NODES);
    let rewards = slice::from_raw_parts_mut(rewards, batch_size);
    let dones = slice::from_raw_parts_mut(dones, batch_size);
    let observations = slice::from_raw_parts_mut(observations, batch_size * OBSERVATION_SIZE);
    let legal_masks = slice::from_raw_parts_mut(legal_masks, batch_size * ACTIONS);

    for env in 0..batch_size {
        let board_start = env * CELLS;
        let parent_start = env * 2 * NODES;
        let observation_start = env * OBSERVATION_SIZE;
        let mask_start = env * ACTIONS;
        step_one(
            actions[env],
            &mut boards[board_start..board_start + CELLS],
            &mut step_counts[env],
            &mut terminated[env],
            &mut parents[parent_start..parent_start + 2 * NODES],
            &mut ranks[parent_start..parent_start + 2 * NODES],
            &mut rewards[env],
            &mut dones[env],
            &mut observations[observation_start..observation_start + OBSERVATION_SIZE],
            &mut legal_masks[mask_start..mask_start + ACTIONS],
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn hex_step_batch_parallel(
    batch_size: usize,
    actions: *const i32,
    boards: *mut i8,
    step_counts: *mut u32,
    terminated: *mut u8,
    parents: *mut i32,
    ranks: *mut u8,
    rewards: *mut f32,
    dones: *mut u8,
    observations: *mut u8,
    legal_masks: *mut u8,
) {
    let actions = slice::from_raw_parts(actions, batch_size);
    let boards = slice::from_raw_parts_mut(boards, batch_size * CELLS);
    let step_counts = slice::from_raw_parts_mut(step_counts, batch_size);
    let terminated = slice::from_raw_parts_mut(terminated, batch_size);
    let parents = slice::from_raw_parts_mut(parents, batch_size * 2 * NODES);
    let ranks = slice::from_raw_parts_mut(ranks, batch_size * 2 * NODES);
    let rewards = slice::from_raw_parts_mut(rewards, batch_size);
    let dones = slice::from_raw_parts_mut(dones, batch_size);
    let observations = slice::from_raw_parts_mut(observations, batch_size * OBSERVATION_SIZE);
    let legal_masks = slice::from_raw_parts_mut(legal_masks, batch_size * ACTIONS);

    let work = actions
        .par_iter()
        .zip(boards.par_chunks_exact_mut(CELLS))
        .zip(step_counts.par_iter_mut())
        .zip(terminated.par_iter_mut())
        .zip(parents.par_chunks_exact_mut(2 * NODES))
        .zip(ranks.par_chunks_exact_mut(2 * NODES))
        .zip(rewards.par_iter_mut())
        .zip(dones.par_iter_mut())
        .zip(observations.par_chunks_exact_mut(OBSERVATION_SIZE))
        .zip(legal_masks.par_chunks_exact_mut(ACTIONS));
    hex_thread_pool().install(|| {
        work.for_each(
            |(
                (
                    (
                        ((((((action, board), step_count), terminated), parents), ranks), reward),
                        done,
                    ),
                    observation,
                ),
                legal_mask,
            )| {
                step_one(
                    *action,
                    board,
                    step_count,
                    terminated,
                    parents,
                    ranks,
                    reward,
                    done,
                    observation,
                    legal_mask,
                );
            },
        );
    });
}
