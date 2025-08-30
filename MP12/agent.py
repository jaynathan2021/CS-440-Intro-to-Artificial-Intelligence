import numpy as np
import utils


class Agent:
    def __init__(self, actions, Ne=40, C=40, gamma=0.7, display_width=18, display_height=10):
        # HINT: You should be utilizing all of these
        self.actions = actions
        self.Ne = Ne  # used in exploration function
        self.C = C
        self.gamma = gamma
        self.display_width = display_width
        self.display_height = display_height
        self.reset()
        # Create the Q Table to work with
        self.Q = utils.create_q_table()
        self.N = utils.create_q_table()
        
    def train(self):
        self._train = True
        
    def eval(self):
        self._train = False

    # At the end of training save the trained model
    def save_model(self, model_path):
        utils.save(model_path, self.Q)
        utils.save(model_path.replace('.npy', '_N.npy'), self.N)

    # Load the trained model for evaluation
    def load_model(self, model_path):
        self.Q = utils.load(model_path)

    def reset(self):
        # HINT: These variables should be used for bookkeeping to store information across time-steps
        # For example, how do we know when a food pellet has been eaten if all we get from the environment
        # is the current number of points? In addition, Q-updates requires knowledge of the previously taken
        # state and action, in addition to the current state from the environment. Use these variables
        # to store this kind of information.
        self.points = 0
        self.s = None
        self.a = None
    
    def update_n(self, state, action):
        # TODO - MP11: Update the N-table.
        # whenever an update happens, increment the action queue
        self.N[state][action] += 1
        
    def update_q(self, s, a, r, s_prime):
        # TODO - MP11: Update the Q-table. 
        # alpha := C / (C + N(s,a)) <-- learning rate
        alpha = self.C / (self.C + self.N[s][a])
        # Q_update formula: new Q state = curr_Q(s,a) + learning rate * (reward + td * future_val - curr_Q(s,a))
        self.Q[s][a] = self.Q[s][a] + alpha * (r + self.gamma * max(self.Q[s_prime]) - self.Q[s][a] )


    def act(self, environment, points, dead):
        '''
        :param environment: a list of [snake_head_x, snake_head_y, snake_body, food_x, food_y, rock_x, rock_y] to be converted to a state.
        All of these are just numbers, except for snake_body, which is a list of (x,y) positions 
        :param points: float, the current points from environment
        :param dead: boolean, if the snake is dead
        :return: chosen action between utils.UP, utils.DOWN, utils.LEFT, utils.RIGHT

        Tip: you need to discretize the environment to the state space defined on the webpage first
        (Note that [adjoining_wall_x=0, adjoining_wall_y=0] is also the case when snake runs out of the playable board)
        '''
        # s' ==> next state 
        s_prime = self.generate_state(environment)

        # TODO - MP12: write your function here
        # 1. Dead check:
        if dead:
            # update Q & N for the prev state
            # reward for snake dying is -1 
            self.update_n(self.s, self.a)
            self.update_q(self.s, self.a, -1, s_prime)
            # reset env
            self.reset()
            # default action
            return utils.RIGHT
        
        # 2. Initialize reward, Update Q & N tables:
        # init reward, snake does not die or get food pellet
        r = -0.1
        # while training, and not 1st step
        if self.train and self.s is not None and self.a is not None:
            # action results in food pellet
            if points > self.points:
                r = 1
            # actually updating Q & N table based on found reward
            self.update_n(self.s, self.a)
            self.update_q(self.s, self.a, r, s_prime)
        # 3. Choose an action:
        # list of all actions in priority
        action_list = [utils.RIGHT, utils.LEFT, utils.DOWN, utils.UP]
        
        # map actions based on explore/exploit while training, otherwise use Q table to determine action
        actions = map(
            lambda chosen_action: (1 if self.N[(*s_prime, chosen_action)] < self.Ne else self.Q[(*s_prime, chosen_action)])
                if self.train else self.Q[(*s_prime, chosen_action)],
                action_list
        )

        # action w/ highest val
        action = action_list[np.argmax(list(actions))]
        
        # 4. Update current state & action 
        self.points = points
        self.s = s_prime
        self.a = action

        # 5. Return action snake took
        return action

    def generate_state(self, environment):
        '''
        :param environment: a list of [snake_head_x, snake_head_y, snake_body, food_x, food_y, rock_x, rock_y] to be converted to a state.
        All of these are just numbers, except for snake_body, which is a list of (x,y) positions 
        '''
        # TODO - MP11: Implement this helper function that generates a state given an environment 

        # finding food near snake's head:
        # check if snake head x val lines up with food x
        if(environment[0] == environment[3]):
            food_dir_x = 0
        else:
            # if the food is to the left of the snake head
            if(environment[0] > environment[3]):
                food_dir_x = 1
            # the food is to the snake head's right
            else:
                food_dir_x = 2

        # check if snake head y val lines up with food y
        if(environment[1] == environment[4]):
            food_dir_y = 0
        else:
            # if the food is above the snake head
            if(environment[1] > environment[4]):
                food_dir_y = 1
            # the food is below the snake head
            else:
                food_dir_y = 2

        # wall & rock check:
        # rock's dim (2x1)  
        rock_pos = [(environment[5], environment[6]), (environment[5]+1, environment[6])]
        adjoining_wall_x = 0
        adjoining_wall_y = 0

        # Check for wall or rock on left or right of the snake head
        # left( rock or left edge of map )
        if environment[0] == 1 or (environment[0]-1, environment[1]) in rock_pos: 
            adjoining_wall_x = 1
        # right( rock or right edge of map )
        elif environment[0] == self.display_width - 2 or (environment[0]+1, environment[1]) in rock_pos:
            adjoining_wall_x = 2 
        
        # Check for wall or rock above or below the snake head
        # top ( rock or top edge of map)
        if environment[1] == 1 or (environment[0], environment[1] -1) in rock_pos: 
            adjoining_wall_y = 1
        # below (rock or bottom edge of map)
        elif environment[1] == self.display_height - 2 or (environment[0], environment[1]+1) in rock_pos:
            adjoining_wall_y = 2 
        
        # body check <--- check if snake head hit body
        # if any of the snake's body(coords) is above the head
        adjoining_body_top = 0
        if ((environment[0], environment[1]-1) in environment[2]):
            adjoining_body_top = 1
        # if any of the snake's body(coords) is below the head
        adjoining_body_bottom = 0
        if ((environment[0], environment[1]+1) in environment[2]):
            adjoining_body_bottom = 1

        # if any of the snake's body(coords) is left of the head
        adjoining_body_left = 0
        if ((environment[0]-1, environment[1]) in environment[2]):
            adjoining_body_left = 1
        # if any of the snake's body(coords) is right of the head
        adjoining_body_right = 0
        if ((environment[0]+1, environment[1]) in environment[2]):
            adjoining_body_right = 1
        

        # formating the state:
        current_state = (food_dir_x, food_dir_y, adjoining_wall_x, adjoining_wall_y, 
                         adjoining_body_top, adjoining_body_bottom, adjoining_body_left, adjoining_body_right)
        return current_state