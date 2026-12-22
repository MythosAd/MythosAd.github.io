import { getPosts } from '../lib/posts';

export async function GET() {
  const posts = await getPosts();
  const text = Object.fromEntries(posts.map((p) => [p.id, (p.body ?? '').toLowerCase().replace(/[*#`>|]+/g, ' ').replace(/\s+/g, ' ')]));
  return new Response(JSON.stringify(text), { headers: { 'Content-Type': 'application/json; charset=utf-8' } });
}
