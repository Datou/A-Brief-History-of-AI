// runner.js — one episode: agent.act(obs) timed in wall clock, fed to env.step().
// Runs in Node and in the browser (global performance.now()).

export async function runEpisode(env, agent, seed, type, { onTick = null } = {}) {
  agent.reset(seed);
  let { obs } = await env.reset(seed, type);
  let result = null;
  while (true) {
    const t0 = performance.now();
    const action = agent.act(obs);
    const actMs = performance.now() - t0;
    result = await env.step(action, { actMs });
    if (onTick) onTick(result, action);
    if (result.done) break;
    obs = result.obs;
  }
  return { summary: result.metrics, log: env.log };
}
