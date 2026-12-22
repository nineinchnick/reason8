with manual as (
    select replay, player, team, seq, frame, command, via, units, options, params,
        inserted, command_id, coalesce(options,0) & 32 <> 0 as shift
    from read_parquet(getvariable('commands'))
    where replay in (select unnest(getvariable('names'))) and frame between 1 and 36000
        and (via='COMMAND' or (ai=255 and options & 16 <> 0))
), selected as (
    select c.*, if(c.via='COMMAND',s.units,c.units) as ids,
        if(c.via='COMMAND',c.seq,min(c.seq) over (
            partition by c.replay,c.team,c.player,c.frame,c.command_id,c.options,c.via,c.inserted
        )) as gesture
    from manual c asof left join read_parquet(getvariable('selections')) s
    on c.replay=s.replay and c.player=s.player and c.seq>=s.seq
)
select replay,team,seq,gesture,frame,command,shift,unnest(ids) as unit_id,
    if(known,params[1],null) as tx, if(known,params[3],null) as tz
from (
    select *, command in ('MOVE','FIGHT') and not inserted
        and (len(params)=3 or (len(params)=6 and via='COMMAND' and len(ids)=1))
        and isfinite(params[1]) and isfinite(params[3]) as known
    from selected
)
