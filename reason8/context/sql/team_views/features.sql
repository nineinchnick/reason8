-- The features with their numbers: a wreck's type by index, none as -1. A feature without
-- an end lasts for ever. `feature_order` is the feature's place in the features table: a
-- view lists its features in that order.
create or replace temp table feature_lives as
select
    features.match_id,
    features.feature_id,
    features.feature_order,
    coalesce(features.x, 0)::float as x,
    coalesce(features.z, 0)::float as z,
    coalesce(features.created_frame, 0) as created_frame,
    coalesce(features.destroyed_frame, getvariable('never_frame')) as destroyed_frame,
    coalesce(features.metal, 0)::float as metal,
    coalesce(features.energy, 0)::float as energy,
    case
        when features.resurrect_as is null or features.resurrect_as = '' then -1
        else coalesce(unit_types.type, getvariable('radar_type'))
    end::integer as wreck_of
from features
left join unit_types on unit_types.unit_def = features.resurrect_as;

-- What is left in a feature after each stretch of reclaiming: what it had less what the
-- stretches that ended so far took, one after another in 32 bits as the loader subtracts
-- them. A row per feature and frame a stretch ended.
create or replace temp table feature_levels as
with taken_so_far as (
    select
        feature.match_id,
        feature.feature_id,
        feature.feature_order,
        feature.metal,
        feature.energy,
        reclaim.frame,
        reclaim.reclaim_order,
        list(coalesce(reclaim.metal, 0)::float) over so_far as metal_taken,
        list(coalesce(reclaim.energy, 0)::float) over so_far as energy_taken
    from feature_lives as feature
    join reclaim
        on reclaim.match_id = feature.match_id
        and reclaim.feature_id = feature.feature_id
    window so_far as (
        partition by feature.match_id, feature.feature_order
        order by reclaim.frame, reclaim.reclaim_order
        rows between unbounded preceding and current row
    )
)

select
    match_id,
    feature_id,
    feature_order,
    frame,
    list_reduce(metal_taken, lambda left_over, taken: left_over - taken, metal) as metal,
    list_reduce(energy_taken, lambda left_over, taken: left_over - taken, energy) as energy
from taken_so_far
qualify row_number() over (
    partition by match_id, feature_order, frame
    order by reclaim_order desc
) = 1;

-- The features of a team's view (`TeamView.features`) as stretches of frames: a feature
-- is there, with the same metal and energy left, from when it appears or a stretch of
-- reclaiming ends to the next one or until it goes. A moment's features are the stretches
-- it falls in, one of each feature there, the same for every team. They are not written
-- once per moment: a map has thousands of features, and few ever change.
create or replace temp table feature_states as
with levels as (
    -- what it had, before any stretch of reclaiming
    select match_id, feature_order, -1 as frame, metal, energy
    from feature_lives
    union all
    select match_id, feature_order, frame, metal, energy
    from feature_levels
),

stretches as (
    select
        level.match_id,
        level.feature_order,
        feature.feature_id,
        feature.x,
        feature.z,
        feature.wreck_of,
        greatest(level.frame, feature.created_frame) as from_frame,
        least(
            lead(level.frame, 1, getvariable('never_frame')) over (
                partition by level.match_id, level.feature_order
                order by level.frame
            ),
            feature.destroyed_frame
        ) as until_frame,
        greatest(level.metal, 0::float) as metal,
        greatest(level.energy, 0::float) as energy
    from levels as level
    join feature_lives as feature
        on feature.match_id = level.match_id
        and feature.feature_order = level.feature_order
)

select *
from stretches
where from_frame < until_frame;
