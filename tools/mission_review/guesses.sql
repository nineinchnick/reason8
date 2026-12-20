-- Use the replay table's groups only within one player and one clip. Unit keys
-- include the ownership interval, so a reused engine ID cannot connect two lives.
create or replace temp table guesses as
with ground as (
    select *,lead(step_index) over (partition by key order by frame,step_index) as next_step
    from commands
    where class in ('scout','raider','assault','artillery','support','antiair')
), gestures as (
    select group_id,frame,step_index,command,
           list(distinct key order by key) as members,
           bool_or(c.target_side='enemy' and t.extractor
               and command in ('ATTACK','AREA_ATTACK','UNIT_SET_TARGET','UNIT_SET_TARGET_NO_GROUND')) as raid
    from ground c left join types t on t.unit_def=c.target_def
    where group_id is not null
    group by group_id,frame,step_index,command
), changes as (
    select *,command in ('STOP','GUARD','PATROL','WAIT') as boundary,
           not list_has_any(members,lag(members) over by_group) as disjoint
    from gestures
    window by_group as (partition by group_id order by frame,step_index)
), episodes as (
    select *,count(*) filter(boundary or disjoint) over (
        partition by group_id order by frame,step_index rows unbounded preceding
    ) as episode
    from changes
), trips as (
    select group_id,episode,min(frame) as departure,max(frame) as last_order,
           last(step_index order by frame,step_index) as last_step
    from episodes where not boundary
    group by group_id,episode having bool_or(raid)
), members as (
    select t.*,c.key,c.until_frame,c.next_step,e.step_index=last_step as final_selection
    from episodes e join ground c using(group_id,frame,step_index)
    join trips t using(group_id,episode)
    where not e.boundary
), raids as (
    select {kind:'Raid','start':departure,
        -- A last order can precede the loss of the remaining units. Do not
        -- extend survivors to the clip edge or follow a reconfigured group.
        'end':case when bool_and(until_frame<=last_tick() and next_step is null
                                  and until_frame is not null) filter(final_selection)
                   then max(until_frame) filter(final_selection) else last_order end,
        units:list(distinct key order by key)} as record
    from members
    group by group_id,episode,departure,last_order
), bombing as (
    select {kind:'Bombing','start':frame,'end':frame,units:list(distinct key order by key)} as record
    from commands where detail='bomber' and command in ('ATTACK','AREA_ATTACK')
    group by frame,step_index
)
select * from raids union all select * from bombing;
