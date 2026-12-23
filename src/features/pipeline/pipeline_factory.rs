use crate::core::afora_error::AforaError;
use crate::features::pipeline::adapters::sequential_pipeline::SequentialPipeline;
use crate::features::pipeline::adapters::threated_subscriber_broadcaster::ThreadedSubscriberBroadcaster;
use crate::features::pipeline::domain::pipeline_config::{ExecutionMode, PipelineConfig};
use crate::features::pipeline::ports::pipeline::Pipeline;
use crate::features::pipeline::ports::subscriber_broadcast::SubscriberBuilder;
use crate::features::tracking_suscribers::tracking_subscriber_factory::{TrackerSubscriberChoice, TrackerSubscriberFactory};

pub struct PipelineFactory;

impl PipelineFactory {
    pub fn build<'a>(pipeline_config: PipelineConfig<'a>) -> Result<Box<dyn Pipeline + 'a>, AforaError> {

        let broadcaster = Box::new(Self::build_broadcaster(
            pipeline_config.subscribers,
            pipeline_config.channel_capacity,
        ));

        match pipeline_config.execution_mode {
            ExecutionMode::Sequential =>
                Ok(Box::new(
                    SequentialPipeline::new(
                        pipeline_config.media_source,
                        pipeline_config.detector,
                        pipeline_config.tracker,
                        broadcaster,
                        pipeline_config.video_info,
                    )
                )),
        }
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
