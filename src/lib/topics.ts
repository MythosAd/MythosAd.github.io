export const TOPICS = ['Reinforcement learning', 'Architecture', 'Theory', 'Agents'] as const;
export type Topic = (typeof TOPICS)[number];

export const topicId = (t: string) => t.toLowerCase().replace(/\s+/g, '-');

export const TOPIC_NOTES: Record<Topic, string> = {
  'Reinforcement learning': 'Reward shaping, policy constraints, and what GRPO-style updates actually do.',
  Architecture: 'Recurrent and state-tracking alternatives to the standard transformer.',
  Theory: 'Expressivity and scaling rules, worked through step by step.',
  Agents: 'Systems that plan, use tools, and learn from their own runs.',
};
