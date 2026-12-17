"""Redis-backed fixed-window rate limiter: one counter per key per minute."""

import time

import redis


class RedisRateLimiter:
    def __init__(self, redis_client: redis.Redis, requests_per_minute: int):
        self.redis = redis_client
        self.limit = requests_per_minute

    def allow(self, key: str) -> bool:
        bucket = f"ratelimit:{key}:{int(time.time() // 60)}"
        pipe = self.redis.pipeline()
        pipe.incr(bucket)
        pipe.expire(bucket, 90)  # outlives its minute even if the clock drifts
        count, _ = pipe.execute()
        return int(count) <= self.limit
