
from typing import Dict, Tuple

from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex
from babybotreprise.control.utils import JointGroup

from torch import nn, Tensor

class ReflexivePolicy(nn.Module):

	def __init__(self, 
			  env,
			  prereaching: PrereachingReflex,
			  grasping: Dict[str, GraspReflex]):

		super().__init__()
		
		self.prereach_reflex: PrereachingReflex = prereaching(env=env)

		# -- Grasp Reflex -- #

		self.grasp_reflexes: Dict[str, GraspReflex] = {}

		for k, grasp_reflex in grasping.items():
			self.grasp_reflexes[k] = grasp_reflex(env=env)
			

	def forward(self, img_left: Tensor, img_right: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:

		ctrl = self.prereach_reflex.step(img_left, img_right)

		for grasp_reflex in self.grasp_reflexes.values():
			ctrl += grasp_reflex.step()

		return ctrl, self.prereach_reflex.targets_pose
	
	@property
	def active_joints(self) -> JointGroup:
		return self.prereach_reflex.controller.active_joints
