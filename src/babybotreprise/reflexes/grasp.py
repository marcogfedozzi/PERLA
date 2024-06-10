import mimoEnv.envs
import mujoco
import mimoEnv

import numpy as np
import mimoEnv.utils as me_utils
import babybotreprise.control.utils as bb_utils


class GraspReflex():
    """
    State machine:

    step: check contact on indicated body (> than threshold). Keep track of time since beginning of contact.
        if timer > min_time and contact on palm -> close
        if timer > min_time and contact on backhand -> open

    Close:
        apply velocity to fingers until contact on fingers is detected
    Open:
        apply velocity on fingers until they are back to the initial (open) position
    """

    STATES = ('rest', 'close', 'open')

    def __init__(self, env: mimoEnv.envs.MIMoDummyEnv, body_name: str, 
                contact_force_threshold: float = 0.1, contact_disp_threshold: float = 0.003,
                contact_time_threshold: float = 0.5, close_velocity: float = 0.1, open_velocity: float = -0.1):
        self.env = env
        self.body_name = body_name
        self.body_id = env.model.body(body_name).id
        self.contact_force_threshold = contact_force_threshold
        self.contact_disp_threshold = contact_disp_threshold
        self.contact_time_threshold = contact_time_threshold
        self.close_velocity = close_velocity
        self.open_velocity = open_velocity

        # NOTE: assume regular structure of the hand where the fingers are the ONLY children of the palm
        self.fingers_body_id = me_utils.get_child_bodies(env.model, self.body_id)[1:] # remove the palm

        # Get all actuated joints in the (hand) subtree
        indexes = bb_utils.IndexGetter(env.model)(root_body_id=self.body_id)
        print(indexes)
        self.jnts = indexes['joints_ids']
        self.actuators = indexes['actuator_ids']

        # Statu var
        self.is_palm_contact = False
        self.is_backhand_contact = False
        self.start_contact_time = None

    def _get_joint_ranges(self, jnts):
        return self.env.model.jnt_range[jnts]
    
    def step(self):

        _now = self.env.data.time
        # Get only the contact sensors of the body
        hand_cnt    = filter(lambda c: c[1] == self.body_id and np.linalg.norm(c[2]) > self.contact_force_threshold, self.env.touch.get_contacts())

        # 1. Are contacts on the palm or backhand?
        _state = "rest"

        # NOTE: contacts on the palm are on the positive y-axis, contacts on the backhand are on the negative y-axis
        for c in hand_cnt:
            c_rel_pos = self.env.touch.get_contact_position_relative(c[0], self.body_id)
            
            if c_rel_pos[1] > self.contact_disp_threshold:
                self.is_palm_contact = True
            elif c_rel_pos[1] < -self.contact_disp_threshold:
                self.is_backhand_contact = True

        # Init timer
        if self.is_palm_contact or self.is_backhand_contact:
            if self.start_contact_time is None:
                self.start_contact_time = self.env.data.time
            else:
                if _now - self.start_contact_time > self.contact_time_threshold:
                    _state = "close" if self.is_palm_contact else "open" # NOTE: if both palm and back touched, open the hand as if only palm
        else:
            self.start_contact_time = None
        
        # 2. Check if fingers are in contact (yes->stop closing/opening)

        fingers_cnt = filter(lambda x: x[1] in self.fingers_body_id and np.linalg.norm(c[2]) > self.contact_force_threshold, self.env.touch.get_contacts())
        if len(list(fingers_cnt)) > 0:
            _state = "rest"
            self.start_contact_time = None

        if _state == "close":
            self._close_grasp()
        elif _state == "open":
            self._open_grasp()
    
    def _close_grasp(self):
        """Send velocity commands to finger actuators.
        NOTE: the this does not take care of stopping the fingers when they are in contact with an object, 
        as it is handled by the step function. 
        """
        ...

    def _open_grasp(self):
        ...