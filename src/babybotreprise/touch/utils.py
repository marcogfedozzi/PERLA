class TouchParams():
    def __init__(self, version):
        if version == "v2":
            from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
            from mimoEnv.envs.custom import L_CLOSED_HAND_V2 as L_CLOSED_HAND
            from mimoEnv.envs.custom import L_OPEN_HAND_V2 as L_OPEN_HAND
            from mimoEnv.envs.custom import L_REST_HAND_V2 as L_REST_HAND
            from mimoEnv.envs.custom import R_CLOSED_HAND_V2 as R_CLOSED_HAND
            from mimoEnv.envs.custom import R_OPEN_HAND_V2 as R_OPEN_HAND
            from mimoEnv.envs.custom import R_REST_HAND_V2 as R_REST_HAND
        else:
            from mimoEnv.envs.custom import TOUCH_PARAMS
            from mimoEnv.envs.custom import L_CLOSED_HAND
            from mimoEnv.envs.custom import L_OPEN_HAND
            from mimoEnv.envs.custom import L_REST_HAND
            from mimoEnv.envs.custom import R_CLOSED_HAND
            from mimoEnv.envs.custom import R_OPEN_HAND
            from mimoEnv.envs.custom import R_REST_HAND
    
        self.params = TOUCH_PARAMS
        self.l_closed_hand = L_CLOSED_HAND
        self.l_open_hand = L_OPEN_HAND
        self.l_rest_hand = L_REST_HAND
        self.r_closed_hand = R_CLOSED_HAND
        self.r_open_hand = R_OPEN_HAND
        self.r_rest_hand = R_REST_HAND