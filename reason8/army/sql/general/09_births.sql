-- Where the player sends new units at birth: every army unit or scout of the player
-- finished in the `birth_frames` after a moment, with the last MOVE, FIGHT or PATROL
-- place of its order queue as it stood `sent_frames` after it was finished
-- (`queue_ends.sent_x`). A place closer than `exit_distance` to where the unit was
-- made is only the step out of the factory: such a unit, like one without such an
-- order, has no destination (`sent` false).
create or replace temp table births as
with born as (
    select
        moment.team,
        moment.frame,
        life.unit_id,
        life.from_frame,
        life.until_frame,
        life.finished_frame,
        life.class,
        life.metal,
        life.created_x,
        life.created_z
    from moments as moment
    join general_lives as life
        on life.team = moment.team and (life.is_army or life.is_scout)
        and life.from_frame <= life.finished_frame and life.finished_frame < life.until_frame
        and life.finished_frame > moment.frame
        and life.finished_frame <= moment.frame + getvariable('birth_frames')
),
sent as (
    select
        born.*,
        if(queue.frame >= born.from_frame, queue.sent_x, null) as x,
        if(queue.frame >= born.from_frame, queue.sent_z, null) as z
    from born
    asof left join queue_ends as queue
        on queue.unit_id = born.unit_id
        and queue.frame <= least(born.finished_frame + getvariable('sent_frames'), born.until_frame - 1)
)

select
    team,
    frame,
    unit_id,
    finished_frame,
    class,
    metal,
    created_x,
    created_z,
    coalesce(
        sqrt(pow(x - created_x, 2) + pow(z - created_z, 2)) >= getvariable('exit_distance'), false
    ) as sent,
    x,
    z
from sent;
