
from typing import Dict, Tuple

from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex
from babybotreprise.control.utils import JointGroup
import mimoEnv.utils as me_utils
from torch import nn, Tensor

class ReflexivePolicy(nn.Module):

	def __init__(self, 
			  env,
			  prereaching: PrereachingReflex,
			  grasping: Dict[str, GraspReflex],
			  reference_body: str):

		super().__init__()

		self.env = env
		
		self.prereach_reflex: PrereachingReflex = prereaching(env=env)

		# -- Grasp Reflex -- #

		self.grasp_reflexes: Dict[str, GraspReflex] = {}

		self.ref_bid = me_utils.get_body_id(env.model, body_name=reference_body)

		for k, grasp_reflex in grasping.items():
			self.grasp_reflexes[k] = grasp_reflex(env=env)
			

	def forward(self, img_left: Tensor, img_right: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:

		ctrl = self.prereach_reflex.step(img_left, img_right)

		for grasp_reflex in self.grasp_reflexes.values():
			ctrl += grasp_reflex.step()

		return ctrl, self.relative_target_pose
	
	@property
	def active_joints(self) -> JointGroup:
		return self.prereach_reflex.controller.active_joints

	def _rel_xpos(self, xpos):
		return me_utils.world_pos_to_body(self.env.data, xpos, self.ref_bid)
	
	def _rel_xquat(self, xquat):
		return me_utils.world_quat_to_body(self.env.data, xquat, self.ref_bid)
	
	@property
	def relative_target_pose(self):
		r = self.prereach_reflex.targets_pose.copy()
		for k, v in r.items():
			v["xpos"] = self._rel_xpos(v["xpos"])
			v["xquat"] = self._rel_xquat(v["xquat"])

		return r