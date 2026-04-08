# src/envs/vlm_reward_wrapper.py
import gymnasium as gym

class PerceptualMotionWrapper(gym.Wrapper):
    def __init__(self, env, vlm_pipeline, alpha=0.3):
        super().__init__(env)
        self.vlm = vlm_pipeline
        self.alpha = alpha # Weight for the perceptual component

    def step(self, action):
        obs, physics_reward, terminated, truncated, info = self.env.step(action)
        
        # Interrogating the VLM for a perceptual score
        # In practice, 'obs' (frame) is passed to a model like CLIP or Video-BLIP
        perceptual_score = self.vlm.get_naturalness_score(obs)
        
        # Combined Reward Function
        total_reward = (1 - self.alpha) * physics_reward + (self.alpha * perceptual_score)
        
        info['perceptual_score'] = perceptual_score
        info['physics_reward'] = physics_reward
        
        return obs, total_reward, terminated, truncated, info