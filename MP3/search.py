import heapq
# You do not need any other imports

def best_first_search(starting_state):
    '''
    Implementation of best first search algorithm

    Input:
        starting_state: an AbstractState object

    Return:
        A path consisting of a list of AbstractState states
        The first state should be starting_state
        The last state should have state.is_goal() == True
    '''
    # we will use this visited_states dictionary to serve multiple purposes
    # - visited_states[state] = (parent_state, distance_of_state_from_start)
    #   - keep track of which states have been visited by the search algorithm
    #   - keep track of the parent of each state, so we can call backtrack(visited_states, goal_state) and obtain the path
    #   - keep track of the distance of each state from start node
    #       - if we find a shorter path to the same state we can update with the new state 
    # NOTE: we can hash states because the __hash__/__eq__ method of AbstractState is implemented
    visited_states = {starting_state: (None, 0)}

    # The frontier is a priority queue
    # You can pop from the queue using "heapq.heappop(frontier)"
    # You can push onto the queue using "heapq.heappush(frontier, state)"
    # NOTE: states are ordered because the __lt__ method of AbstractState is implemented
    frontier = []
    heapq.heappush(frontier, starting_state)
    
    # TODO(III): implement the rest of the best first search algorithm
    # HINTS:
    #   - add new states to the frontier by calling state.get_neighbors()
    #   - check whether you've finished the search by calling state.is_goal()
    #       - then call backtrack(visited_states, state)...
    # Your code here ---------------------------------------------

    curr_pos = starting_state
    while frontier:
        neighbors = curr_pos.get_neighbors()
        idx = 0  
        while idx < len(neighbors):
            neighbor = neighbors[idx]
            neighbor_cost = neighbor.dist_from_start + neighbor.h
            if not (neighbor in visited_states) or visited_states[neighbor][1] > neighbor_cost:
                visited_states[neighbor] = (curr_pos, neighbor_cost)
                heapq.heappush(frontier, neighbor)

            idx += 1  

        shortest_neighbor = heapq.heappop(frontier)
        if shortest_neighbor.is_goal():
            return backtrack(visited_states, shortest_neighbor)
        curr_pos = shortest_neighbor

    return []


# TODO(III): implement backtrack method, to be called by best_first_search upon reaching goal_state
# Go backwards through the pointers in visited_states until you reach the starting state
# NOTE: the parent of the starting state is None
def backtrack(visited_states, goal_state):
    path = []
    # print(visited_states)
    # Your code here ---------------------------------------------

    rev_state = goal_state

    while rev_state in visited_states:
        path.insert(0, rev_state)
        rev_state = visited_states[rev_state][0]

    return path