import numpy as np
from tensordict import TensorDict
from typing import Dict, Tuple

import babybotreprise as bbr
from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex
from babybotreprise.control.utils import JointGroup

from torch import nn, Tensor

class ReflexivePolicy(nn.Module):

	def __init__(self, env, prereaching_params, control_params, grasp_params, vision_params, touch_params, vis_device = "cpu"):

		super().__init__()
		
		ctrl_params = bbr.control.params.body_ctrls.get_ctrl(**control_params)

		# Define the prereaching reflex
		prf = prereaching_params

		self. prereach_reflex = PrereachingReflex(env, 
			head_target_name='head_target',
			left_hand_target_name='hand_target',
			right_hand_target_name='hand_target_1', 
			handedness=prf.handedness, dominant_eye=prf.dominant_eye, 
			scheduler_type=prf.scheduler_type,
			complex_sched_weights=np.array(prf.complex_sched_weights),
			period=prf.period, dist_args=prf.dist_args,
			hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg', 'lower_body'],
			reference_qpos=env.target_joint_posture,
			noise_params=ctrl_params.noise_params,
			field_params=ctrl_params.field_params, 
			joint_ctrl_params=ctrl_params.joint_ctrl_params,
			vision_params=vision_params,
			vis_device=vis_device
		)

		# -- Grasp Reflex -- #

		self.grasp_reflex_l = GraspReflex(env, "left_hand", 
						**(grasp_params.left))
		self.grasp_reflex_l.store_rest_pose(touch_params.l_rest_hand)
		self.grasp_reflex_l.store_open_pose(touch_params.l_open_hand)
		self.grasp_reflex_l.store_close_pose(touch_params.l_closed_hand)
		
		self.grasp_reflex_r = GraspReflex(env, "right_hand", 
						**(grasp_params.right))
		self.grasp_reflex_r.store_rest_pose(touch_params.r_rest_hand)
		self.grasp_reflex_r.store_open_pose(touch_params.r_open_hand)
		self.grasp_reflex_r.store_close_pose(touch_params.r_closed_hand)


	def forward(self, img_left: Tensor, img_right: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:

		ctrl = self.prereach_reflex.step(img_left, img_right)

		ctrl += self.grasp_reflex_l.step()
		ctrl += self.grasp_reflex_r.step()

		return ctrl, self.prereach_reflex.targets_xpos, self.prereach_reflex.targets_xquat
	
	@property
	def active_joints(self) -> JointGroup:
		return self.prereach_reflex.controller.active_joints
