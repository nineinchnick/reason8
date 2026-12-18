-- One row per mission with its fight (`04_mission_deaths.sql`) and contact
-- (`05_mission_contact.sql`). ``trade`` is the net scored metal as a share of all the
-- scored metal destroyed, from -1 (only lost) to 1 (only destroyed); 0 when nothing was.
-- A mission not of ``scored_statuses`` has no fight, contact or trade (null).
create or replace temp table mission_outcomes as
with fight as (
    select
        team,
        mission,
        sum(scored_metal) filter (where killed) as killed_metal,
        sum(scored_metal) filter (where lost) as lost_metal,
        sum(metal) filter (where killed) as killed_plain_metal,
        sum(metal) filter (where lost) as lost_plain_metal,
        sum(value) filter (where killed) as killed_value,
        sum(value) filter (where lost) as lost_value,
        sum(scored_metal) filter (where lost and of_sent) as lost_sent_metal,
        sum(scored_metal) filter (where lost and own_structure) as lost_structure_metal,
        sum(scored_metal) filter (where lost and near_target) as lost_near_target_metal,
        count(*) filter (where killed and extractor) as extractors_killed,
        count(*) filter (where lost and extractor) as extractors_lost
    from mission_deaths
    group by all
),
joined as (
    select
        mission.*,
        scored.status is not null as scored,
        coalesce(sent.units_sent, 0) as units_sent,
        coalesce(sent.metal_sent, 0) as metal_sent,
        coalesce(sent.units_sent_at_start, 0) as units_sent_at_start,
        coalesce(sent.metal_sent_at_start, 0) as metal_sent_at_start,
        sent.distance_at_send,
        contact.contact_frame,
        contact.first_hit_frame,
        coalesce(fight.killed_metal, 0) as killed_metal,
        coalesce(fight.lost_metal, 0) as lost_metal,
        coalesce(fight.killed_plain_metal, 0) as killed_plain_metal,
        coalesce(fight.lost_plain_metal, 0) as lost_plain_metal,
        coalesce(fight.killed_value, 0) as killed_value,
        coalesce(fight.lost_value, 0) as lost_value,
        coalesce(fight.lost_sent_metal, 0) as lost_sent_metal,
        coalesce(fight.lost_structure_metal, 0) as lost_structure_metal,
        coalesce(fight.lost_near_target_metal, 0) as lost_near_target_metal,
        coalesce(fight.extractors_killed, 0) as extractors_killed,
        coalesce(fight.extractors_lost, 0) as extractors_lost
    from mission_windows as mission
    left join scored_statuses as scored using (status)
    left join fight using (team, mission)
    left join mission_sent as sent using (team, mission)
    left join mission_contact as contact using (team, mission)
)
select
    *,
    case
        when not scored then null
        when killed_metal + lost_metal > 0
            then (killed_metal - lost_metal) / (killed_metal + lost_metal)
        else 0
    end as trade
from joined;
