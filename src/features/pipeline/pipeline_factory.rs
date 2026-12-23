use crate::core::afora_error::AforaError;
use crate::features::pipeline::adapters::sequential_pipeline::SequentialPipeline;
use crate::features::pipeline::adapters::staged_pipeline::StagedPipeline;
use crate::features::pipeline::adapters::tracking_stage::TrackingStage;
use crate::features::pipeline::adapters::threated_subscriber_broadcaster::ThreadedSubscriberBroadcaster;
use crate::features::pipeline::domain::pipeline_config::{ExecutionMode, PipelineConfig};
use crate::features::pipeline::ports::pipeline::Pipeline;
use crate::features::pipeline::ports::subscriber_broadcast::SubscriberBuilder;
use crate::features::tracking_suscribers::tracking_subscriber_factory::{TrackerSubscriberChoice, TrackerSubscriberFactory};

pub struct PipelineFactory;

impl PipelineFactory {
    pub fn build<'a>(pipeline_config: PipelineConfig<'a>) -> Result<Box<dyn Pipeline + 'a>, AforaError> {

        let c = pipeline_config;
        let broadcaster = Box::new(Self::build_broadcaster(c.subscribers, c.channel_capacity));
        let stage = TrackingStage::new(c.tracker, broadcaster);

        Ok(match c.execution_mode {
            ExecutionMode::Sequential => {
                Box::new(SequentialPipeline::new(c.media_source, c.detector, stage, c.video_info))
            }
            ExecutionMode::Staged => {
                Box::new(StagedPipeline::new(c.media_source, c.detector, stage, c.video_info))
            }
        })
    }

    fn build_broadcaster(
        subscriber_choices: Vec<TrackerSubscriberChoice>,
        capacity: usize,
    ) -> ThreadedSubscriberBroadcaster {
        let builders: Vec<(SubscriberBuilder, bool, &'static str)> = subscriber_choices
            .into_iter()
            .map(|choice| -> (SubscriberBuilder, bool, &'static str) {
                let (wants_images, name) = (choice.wants_images(), choice.name());
                (Box::new(move || TrackerSubscriberFactory::build(choice)), wants_images, name)
            })
            .collect();

        ThreadedSubscriberBroadcaster::new(builders, capacity)
    }
}
