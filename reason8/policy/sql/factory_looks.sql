-- The frames at which a factory's repeat and queue are read before and after each look at it
-- (`batches`: the units a player adds, with those taken out right before). Players switch the
-- repeat right before or right after their clicks, so a switch at most `look_frames` away
-- belongs to the look, and to the earlier of two: every look starts from what the one before
-- left, and no switch counts twice.
--
-- A look replaces the queue when all the units it found there were taken out next to its own.
-- Taking units out has no sample, so it is told of the next look that adds units, or of the
-- one before when none follows.
create or replace temp table factory_looks as
with neighbours as (
    select
        *,
        lag(last_frame) over in_factory as previous_last_frame,
        lead(first_frame) over in_factory as next_first_frame
    from batches
    window in_factory as (partition by builder_id order by first_frame, batch_index, player_slot)
),

replacing as (
    select distinct on (emptied.unit_id, emptied.frame)
        look.builder_id,
        look.player_slot,
        look.batch_index
    from emptied_queues as emptied
    join batches as look
        on look.builder_id = emptied.unit_id
        and look.adds
        and emptied.frame between look.first_frame - getvariable('look_frames')
            and look.last_frame + getvariable('look_frames')
    order by
        emptied.unit_id,
        emptied.frame,
        look.last_frame < emptied.frame,
        abs(look.first_frame - emptied.frame),
        look.batch_index,
        look.player_slot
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
    least(last_frame + getvariable('look_frames'), next_first_frame - 1) as after_frame,
    exists (
        from replacing
        where replacing.builder_id = neighbours.builder_id
            and replacing.player_slot = neighbours.player_slot
            and replacing.batch_index = neighbours.batch_index
    ) as replaces
from neighbours;
