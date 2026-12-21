-- A health drop between snapshots is dated to the first earlier report of
-- team damage. Neither the damaged unit nor its place was known that early.
delete from hurt where how = 'damaged';

-- Even a later, genuine hit can be folded into a threat opened by inferred
-- damage. Keep the independent sighting runs and use direct hit/loss rows
-- for the remaining alerts. Step threat size is recomputed from team sight.
delete from threats where kind not in ('sighted', 'massing');
insert into threats (team, frame, kind, x, z, enemy_metal)
select distinct team, frame, how, x, z, 0 from hurt;
