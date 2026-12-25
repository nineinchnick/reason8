-- The frames at which a factory's repeat is read before and after each look at it (a batch of
-- orders to it). Players switch the repeat right before or right after their clicks, so a
-- switch at most `look_frames` away belongs to the look, and to the earlier of two: every
-- look starts from what the one before left, and no switch counts twice.
create or replace temp table factory_looks as
with looks as (
    select
        builder_id,
        player_slot,
        batch_index,
        min(frame) as first_frame,
        max(frame) as last_frame
    from factory_orders
    where builder_id is not null
    group by all
),

neighbours as (
    select
        *,
        lag(last_frame) over in_factory as previous_last_frame,
        lead(first_frame) over in_factory as next_first_frame
    from looks
    window in_factory as (partition by builder_id order by first_frame, batch_index, player_slot)
)

select
    builder_id,
    player_slot,
    batch_index,
    greatest(
        first_frame - getvariable('look_frames') - 1,
        -- the earlier look's own `after_frame`, written the same way; `least` skips a null,
        -- so a factory's first look needs a case of its own
        if(
            previous_last_frame is null,
            null,
            least(previous_last_frame + getvariable('look_frames'), first_frame - 1)
        )
    ) as before_frame,
    least(last_frame + getvariable('look_frames'), next_first_frame - 1) as after_frame
from neighbours;
